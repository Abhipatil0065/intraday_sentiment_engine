"""SESSION-AWARE GLOBAL EQUITY CARD (one card, NOW-only, never persisted).

Takes equity-relevant news signals for today, filters them to the active
session's region via EQUITY_SESSION_MAP keywords (index names, regional
central banks, regional macro/earnings terms), and scores them with the
SAME sentiment_engine.compute() contract the metal cards use - BINARY BIAS:
the label is the sign of the net news score, never NO_BIAS / NEUTRAL.

Zero regional matches -> 50/50 payload (no_data=True) that CARRIES FORWARD
the last bias published for that region (stale=True), falling back to the
newest article's direction and then DEFAULT_BIAS - never an error, never a
withheld verdict. State is keyed per region ("EQUITY:<region>") so a session
switch cannot reuse another region's history. No DB rows are written; the
pipeline keeps the result in memory and main.py serves it inside
/api/dashboard.

Task 7: equity card has its OWN relevance table (EQUITY_RELEVANCE in config),
separate from BITCOIN's slot. Inputs: EQUITIES + central bank + macro data +
earnings + geopolitical + banking stress + risk sentiment categories,
filtered by active region keywords. Direction: hawkish policy, hot inflation,
rising yields, escalation -> bearish; cuts, easing, earnings beats, strong
growth data -> bullish. Surprise, tier, decay and repeat rules from earlier
tasks apply.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import re

from app.analysis.cue_rules import detect_direction
from app.analysis.display import to_display
from app.analysis.event_clustering import normalise_tokens
from app.analysis.release_surprise import (
    combine_prints_for_asset,
    parse_all,
)
from app.analysis.sentiment_engine import (
    Bias,
    WeightedSignal,
    payload_score,
    EPS,
)
from app.analysis.sentiment_engine import (
    compute as compute_sentiment,
)
from app.config import EQUITY_RELEVANCE
from app.logging_conf import get_logger
from app.market.session_detector import (
    EQUITY_SESSION_MAP,
    SessionName,
    equity_keywords,
    equity_session,
    equity_title,
)
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
)
from app.utils import timeutils as T

log = get_logger(__name__)


@dataclass
class EquityCardResult:
    """In-memory verdict for the one global equity card (always directional)."""

    region: str
    title: str
    symbol: str
    score: float = 0.0
    # The pre-clamp net score, for logging only: `score` is what the payload
    # shows, so a tie-break can never contradict its badge.
    raw_score: float = 0.0
    # TASK 2: the aggregate totals, so the session card reports the same r as
    # the asset cards. Zero (not None) because this object is constructed
    # in-memory rather than read back from a nullable column.
    bull: float = 0.0
    bear: float = 0.0
    confidence: float = 0.0
    bias: str = Bias.NEUTRAL.value
    mode: str = "heuristic"
    drivers: list = field(default_factory=list)
    contributing_articles: int = 0
    signal_count: int = 0       # signals that reached this region in the window
    no_data: bool = True
    # Kept for schema backward compatibility; neutral_card never carries forward.
    stale: bool = False
    note: str = ""
    last_updated: str = ""
    # Same three fields the asset cards expose: contradiction flag and the
    # 15-minute same-direction burst counts behind the score.
    contradiction_detected: bool = False
    burst_bull: int = 0
    burst_bear: int = 0
    market_label: str = ""


def _region_of(session: SessionName) -> str:
    if session in (SessionName.ASIA, SessionName.EUROPE, SessionName.US):
        return session.value
    return "US"


def _state_key(region: str) -> str:
    """Carry-forward namespace for one region (mirrors the frontend flip key)."""
    return f"EQUITY:{region}"


_US_GENERIC_EARNINGS = frozenset({
    "earnings", "profit", "revenue", "eps", "guidance",
})


@lru_cache(maxsize=256)
def _kw_pattern(keyword: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(keyword.lower())}(?!\w)")


def _matched_keywords(text: str, keywords: Sequence[str]) -> list[str]:
    lowered = (text or "").lower()
    return [k for k in keywords if k and _kw_pattern(k).search(lowered)]


def _matches_region(text: str, keywords: Sequence[str],
                    session: SessionName | None = None) -> bool:
    hits = _matched_keywords(text, keywords)
    if not hits:
        return False
    # Generic earnings terms (earnings/profit/revenue/eps/guidance) should not
    # claim an explicitly European or Asian corporate headline for US EQUITY.
    if session is SessionName.US and set(hits).issubset(_US_GENERIC_EARNINGS):
        for other in (SessionName.ASIA, SessionName.EUROPE):
            if _matched_keywords(text, equity_keywords(other)):
                return False
    return True


def _aware_utc(dt: datetime | None) -> datetime | None:
    """Aware UTC copy of a published_at, or None (naive -> UTC, like clustering)."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


# Same 30-minute window ``cluster_signals`` uses for near-duplicate joins, so
# the title fallback below can never merge stories that clustering itself
# would keep apart. The event_key / cluster_id identity has no window: one
# event is one story for the whole day, that is what the key MEANS.
_TITLE_WINDOW = timedelta(minutes=30)


def _collapse_cross_asset(signals: list[WeightedSignal],
                          now: datetime | None = None) -> list[WeightedSignal]:
    """
    ONE story, ONE vote in the equity aggregate (2026-10-13).

    One article is classified against every asset it could touch, so the
    pipeline built one WeightedSignal PER ASSET_IMPACT ROW - copies sharing a
    single title but a different asset (e.g. XAUUSD + XAGUSD + BTCUSD news on
    the same headline). ``cluster_signals`` groups by asset FIRST, so those
    copies never meet there, and ``region_signals`` then re-tags EVERY
    region-matching copy as Asset.EQUITY. Without this collapse the story
    scored once per impact row and the card printed the identical (same
    direction) headline several times in its BULLISH / BEARISH driver lists,
    each copy inflating the net score.

    Copies collapse by cluster identity - ``event_key`` (the ingestion-level
    event), then ``cluster_id``, then the exact normalised title INSIDE a
    30-minute window (which also merges the same headline stored twice under
    different GUIDs) - and by direction, so two genuinely opposing readings of
    one event stay two votes, exactly like ``cluster_signals`` does. The
    surviving member is the copy with the highest weight under the same
    formula the scoring engine uses, so the representative is the one that
    contributes most anyway, and it keeps the strongest corroboration in the
    group (a per-asset boost ``cluster_signals`` already granted is not thrown
    away).

    A signal with no usable identity passes through untouched. Input objects
    are never mutated: the winner is returned via ``dataclasses.replace``.
    """
    from app.analysis.sentiment_engine import _signal_weight

    def _title_key(s: WeightedSignal) -> str:
        return " ".join(sorted(normalise_tokens(s.title or "")))

    groups: dict[tuple, list[WeightedSignal]] = {}
    order: list[tuple] = []
    for idx, s in enumerate(signals):
        stamp = _aware_utc(s.published_at)
        title_key = _title_key(s)
        key: tuple | None = None

        # 1. Exact event identity: one event is one story, all day.
        event_id = s.event_key or s.cluster_id
        if event_id:
            candidate = ("event", event_id, s.direction)
            if candidate in groups:
                key = candidate

        # 2. Title fallback, inside the 30-minute window: the same headline
        #    stored twice (different GUIDs, so different event keys) or
        #    carried by sources with no event identity at all. May join a
        #    group opened under either identity.
        if key is None and title_key:
            for existing in order:
                if existing[0] == "raw":
                    continue
                rep = groups[existing][0]
                if rep.direction != s.direction:
                    continue
                if _title_key(rep) != title_key:
                    continue
                rep_stamp = _aware_utc(rep.published_at)
                if stamp is None or rep_stamp is None:
                    continue
                if abs((stamp - rep_stamp).total_seconds()) <= \
                        _TITLE_WINDOW.total_seconds():
                    key = existing
                    break

        # 3. Nothing to join: open a new group.
        if key is None:
            if event_id:
                key = ("event", event_id, s.direction)
            elif title_key:
                key = ("title", title_key, s.direction, idx)
            else:
                # No fingerprint at all: keep it as its own vote.
                key = ("raw", idx)

        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(s)

    out: list[WeightedSignal] = []
    for key in order:
        members = groups[key]
        if len(members) == 1:
            out.append(members[0])
            continue
        winner = max(members, key=lambda m: _signal_weight(m, now))
        best_corr = max(float(m.corroboration or 1.0) for m in members)
        if best_corr > float(winner.corroboration or 1.0):
            winner = replace(winner, corroboration=best_corr)
        out.append(winner)
    return out


# Categories the equity card listens to (Task 7 + Oil supply shocks).
EQUITY_CATEGORIES = {
    NewsCategory.EQUITIES,
    NewsCategory.CENTRAL_BANK,
    NewsCategory.INTEREST_RATES,
    NewsCategory.INFLATION,
    NewsCategory.EMPLOYMENT,
    NewsCategory.GDP,
    NewsCategory.TREASURY_YIELDS,
    NewsCategory.USD_DXY,
    NewsCategory.GEOPOLITICS,
    NewsCategory.RISK_SENTIMENT,
    NewsCategory.BANKING_FINANCIAL_STRESS,
    NewsCategory.OIL_ENERGY,
}

# Major global shocks carry over across non-home regions at reduced weight.
GLOBAL_SHOCK_CARRYOVER = 0.45

_LOCAL_SCOPE_TOKENS = (
    "ecb", "european central bank", "lagarde", "bank of england", "boe",
    "bundesbank", "swiss national bank", "snb", "boj", "bank of japan",
    "rba", "rbi", "pboc", "bank of korea",
    "dax", "stoxx", "ftse", "cac 40", "cac40", "nikkei", "topix",
    "hang seng", "hsi", "kospi", "nifty", "sensex", "asx",
    "s&p 500", "nasdaq", "dow jones", "russell 2000",
    "apple", "microsoft", "amazon", "nvidia", "google", "meta", "tesla",
    "asml", "sap", "lvmh", "toyota", "sony", "samsung", "tsmc",
)


def _is_major_global_shock(s: WeightedSignal) -> bool:
    """True for systemic cross-border shocks that affect all equity regions."""
    from app.analysis.transmission_map import (
        EventType,
        detect_event_types,
        is_major_geopolitical_escalation,
        is_routine_battlefield_update,
        oil_tightness_allowed,
    )

    title = s.title or ""
    if is_routine_battlefield_update(title):
        return False

    severe = (
        s.importance is EconomicImportance.VERY_HIGH
        or (s.importance is EconomicImportance.HIGH and s.strength is ImpactStrength.VERY_HIGH)
    )
    if not severe:
        return False

    detected = set(detect_event_types(title, s.category))
    lowered = title.lower()
    if EventType.GEOPOLITICAL_RISK in detected and is_major_geopolitical_escalation(title):
        return True
    if EventType.GEOPOLITICAL_DEESCALATION in detected:
        # Cross-border peace/ceasefire moves global risk sentiment, except local CB headlines.
        if not any(_kw_pattern(k).search(lowered) for k in ("ecb", "boj", "boe", "rba")):
            return True
    if EventType.OIL_SUPPLY_TIGHTNESS in detected and oil_tightness_allowed(lowered):
        return True
    if EventType.BANKING_STRESS in detected:
        return True
    if EventType.RECESSION_CUT in detected:
        return True
    if EventType.RISK_OFF in detected and not any(_kw_pattern(k).search(lowered) for k in _LOCAL_SCOPE_TOKENS):
        return True
    return False


def _equity_relevance(category: NewsCategory) -> float:
    """Equity card's own relevance table (config.EQUITY_RELEVANCE)."""
    return EQUITY_RELEVANCE.get(category.value, 0.10)


def region_signals(signals: Sequence[WeightedSignal],
                   session: SessionName) -> list[WeightedSignal]:
    """Equity signals matching this region (full weight) or global shocks (reduced weight)."""
    keywords = equity_keywords(session)
    if not keywords:
        return []
    native_keys = {
        ((s.title or "").strip().lower(), s.event_key or "")
        for s in signals
        if s.asset is Asset.EQUITY
    }
    out = []
    for s in signals:
        if s.category not in EQUITY_CATEGORIES:
            continue
        title_key = ((s.title or "").strip().lower(), s.event_key or "")
        if s.asset is not Asset.EQUITY and title_key in native_keys:
            continue
        direct = _matches_region(s.title, keywords, session=session)
        global_shock = False if direct else _is_major_global_shock(s)
        if direct or global_shock:
            # Regional news keeps full category relevance; global shocks carry over
            # to non-matching regions at reduced weight. Preserve 0.0 for suppressed items.
            equity_rel = _equity_relevance(s.category)
            if global_shock:
                equity_rel *= GLOBAL_SHOCK_CARRYOVER
            if s.relevance == 0.0:
                equity_rel = 0.0
            direction = s.direction
            if global_shock and s.asset is not Asset.EQUITY:
                from app.analysis.transmission_map import resolve as resolve_tm
                resolved = resolve_tm(s.title, s.category)[Asset.EQUITY]
                if resolved.direction is not Direction.NEUTRAL:
                    direction = resolved.direction
            out.append(WeightedSignal(
                asset=Asset.EQUITY,  # proxy asset for scoring engine
                title=s.title,
                direction=direction,
                strength=s.strength,
                importance=s.importance,
                published_at=s.published_at,
                relevance=equity_rel,
                persistence=s.persistence,
                source_quality=s.source_quality,
                session_multiplier=s.session_multiplier,
                is_primary=s.is_primary,
                event_key=s.event_key,
                cluster_id=s.cluster_id,
                corroboration=s.corroboration,
                category=s.category,
                reason=s.reason,
                transmission=s.transmission,
                report_kind=s.report_kind,
                mode=s.mode,
                surprise_weight=s.surprise_weight,
                # Overnight admission: keep the proxy's freshness aligned with
                # the signal it copies, so an off-window headline admitted this
                # morning is not aged out of the equity card.
                age_reference_utc=getattr(s, "age_reference_utc", None),
                market_label=getattr(s, "market_label", ""),
            ))
    return out


def neutral_card(session: SessionName, reason: str = "",
                 now: datetime | None = None) -> EquityCardResult:
    """Explicit NEUTRAL / NO SIGNAL card for a region with no current news."""
    info = EQUITY_SESSION_MAP.get(session, {})
    region = _region_of(session)
    return EquityCardResult(
        region=region,
        title=str(info.get("title", region + " EQUITY")),
        symbol=str(info.get("symbol", "")),
        score=0.0,
        raw_score=0.0,
        confidence=0.0,
        bias=Bias.NEUTRAL.value,
        mode="heuristic",
        drivers=[],
        contributing_articles=0,
        signal_count=0,
        no_data=True,
        stale=False,
        note=reason or f"No {region} equities news in the window (NEUTRAL / NO SIGNAL).",
        last_updated=T.stamp(),
        market_label=T.market_status_label(Asset.EQUITY, now),
    )


def build_equity_card(all_signals: Sequence[WeightedSignal],
                      now: datetime | None = None,
                      session: SessionName | None = None) -> EquityCardResult:
    """Score the active region's equity-relevant signals into one card verdict."""
    active = session or equity_session()
    if active is SessionName.OFF_HOURS:
        active = equity_session()
    native_keys = {
        ((s.title or "").strip().lower(), s.event_key or "")
        for s in all_signals
        if s.asset is Asset.EQUITY
    }
    matched = region_signals(all_signals, active)
    if not matched:
        return neutral_card(active, now=now)

    proxy = []
    for s in matched:
        # Task 3b: an ACTUAL scheduled-data print is read with the equity
        # card's OWN direction column (equity_direction) - hot inflation/yields
        # bearish, strong growth/jobs/PMI bullish, higher unemployment/claims
        # bearish - never with the metals/bitcoin column the asset cards use.
        title_key = ((s.title or "").strip().lower(), s.event_key or "")
        if s.report_kind is ReportKind.ACTUAL:
            text = f"{s.title} {s.reason or ''}"
            prints = parse_all(text)
            if prints:
                direction, _ = combine_prints_for_asset(
                    Asset.EQUITY, prints, s.direction,
                    use_equity_column=True, text=text)
            else:
                direction = s.direction
        elif title_key in native_keys:
            # First-class Asset.EQUITY signals already resolved all rules
            # (jobs=MIXED, recession cuts=BEARISH, USD/oil glut=NEUTRAL).
            direction = s.direction
        else:
            # Legacy proxy copy without native Asset.EQUITY row: apply equity cues.
            equity_dir = detect_direction(s.title, equity=True)
            if equity_dir in (Direction.NEUTRAL, Direction.MIXED):
                direction = s.direction
            else:
                direction = equity_dir
        proxy.append(WeightedSignal(
            asset=Asset.EQUITY, title=s.title, direction=direction,
            strength=s.strength, importance=s.importance,
            published_at=s.published_at, relevance=s.relevance,
            persistence=s.persistence, source_quality=s.source_quality,
            session_multiplier=s.session_multiplier, is_primary=s.is_primary,
            event_key=s.event_key, cluster_id=s.cluster_id,
            corroboration=s.corroboration, category=s.category,
            reason=s.reason, transmission=s.transmission,
            report_kind=s.report_kind, mode=s.mode,
            surprise_weight=s.surprise_weight,
            age_reference_utc=getattr(s, "age_reference_utc", None),
            market_label=getattr(s, "market_label", "")))
    # One story, one vote: drop the per-asset copies of the same headline
    # BEFORE scoring, otherwise a macro story that routed to gold, silver and
    # bitcoin at ingest is counted (and displayed) once per impact row.
    proxy = _collapse_cross_asset(proxy, now)
    # Task 4: the equity card reuses the same single tier multiplier table
    # and applies it once per signal, via sentiment_engine._signal_weight
    # (compute). No duplicate tier logic here, so importance and tier never
    # double-count.
    result = compute_sentiment(proxy, Asset.EQUITY, now=now,
                               history_key=_state_key(_region_of(active)))
    info = EQUITY_SESSION_MAP.get(active, {})
    region = _region_of(active)
    drivers = []
    # Show BOTH sides, side by side: the engine already splits its drivers into
    # bull_drivers / bear_drivers (each capped at 3). result.drivers carries only
    # the leading side, so reading it alone hides the opposing side's headlines -
    # that is why a BULLISH card hid its bear drivers and a BEARISH card hid its
    # bull drivers (and mislabeled them under bull_headlines).
    for side in (result.bull_drivers or []), (result.bear_drivers or []):
        for d in list(side)[:3]:
            direc = d.direction.value if isinstance(d.direction, Direction) else str(d.direction)
            drivers.append({"title": d.title,
                            "contribution": round(float(d.contribution), 4),
                            "direction": direc,
                            "weight": round(float(d.weight), 4)})
    bias = result.bias.value if isinstance(result.bias, Bias) else str(result.bias)
    # Same rule as the asset cards (label/percentage consistency): the payload
    # score must sit on the label's side, so a tie-break that named the other
    # side publishes the small lean instead of the raw (contradicting) score.
    # The raw value is kept alongside it for logging only. Idempotent - compute
    # applies the same rule - so this is the card's own copy of the guarantee.
    score = payload_score(result.raw_score, result.bias)
    return EquityCardResult(
        region=region,
        title=str(info.get("title", equity_title(active))),
        symbol=str(info.get("symbol", "")),
        score=float(score),
        raw_score=float(result.raw_score),
        bull=float(getattr(result, "bull_weight", 0.0)),
        bear=float(getattr(result, "bear_weight", 0.0)),
        confidence=float(result.confidence),
        bias=bias,
        mode=getattr(result, "mode", "heuristic"),
        drivers=drivers,
        contributing_articles=int(result.contributing_articles),
        signal_count=int(getattr(result, "signal_count", 0)),
        no_data=False,
        stale=bool(getattr(result, "stale", False)),
        note="",
        last_updated=T.stamp(),
        contradiction_detected=bool(getattr(
            result, "contradiction_detected", False)),
        burst_bull=int(getattr(result, "burst_bull", 0) or 0),
        burst_bear=int(getattr(result, "burst_bear", 0) or 0),
        market_label=T.market_status_label(Asset.EQUITY, now),
    )


def to_payload(card: EquityCardResult) -> dict:
    """Plain dict for /api/dashboard (matches schemas.EquityCard)."""
    _bull_w = float(card.bull)
    _bear_w = float(card.bear)
    _bias = card.bias
    if _bias == "NEUTRAL":
        if card.contributing_articles == 0:
            _neutral_label = "No relevant news"
        elif card.contradiction_detected:
            _neutral_label = "Conflicting evidence"
        else:
            _neutral_label = "Evidence too weak"
        _evidence_detail = f"evidence: bull {_bull_w:.2f} / bear {_bear_w:.2f}"
        _display_score_arg = 0.0
    else:
        _neutral_label = ""
        _evidence_detail = ""
        _display_score_arg = float(card.score)
    result = {
        "region": card.region,
        "title": card.title,
        "symbol": card.symbol,
        "score": float(card.score),
        "confidence": float(card.confidence),
        "bias": card.bias,
        "mode": card.mode,
        "drivers": list(card.drivers),
        "contributing_articles": int(card.contributing_articles),
        "signal_count": int(getattr(card, "signal_count", 0)),
        "no_data": bool(card.no_data),
        "stale": bool(card.stale),
        "note": card.note,
        "last_updated": card.last_updated,
        "contradiction_detected": bool(card.contradiction_detected),
        "burst_bull": int(card.burst_bull),
        "burst_bear": int(card.burst_bear),
        "market_label": getattr(card, "market_label", ""),
        "bull": _bull_w,
        "bear": _bear_w,
        "neutral_label": _neutral_label,
        "evidence_detail": _evidence_detail,
    }
    _drivers = [d for d in (list(card.drivers) or []) if isinstance(d, dict)]
    result["bull_headlines"] = [
        d.get("title", "") for d in _drivers if str(d.get("direction", "")).upper() == "BULLISH"
    ][:3]
    result["bear_headlines"] = [
        d.get("title", "") for d in _drivers if str(d.get("direction", "")).upper() == "BEARISH"
    ][:3]
    # Step 8: pass the same tie-break flag the asset cards use, derived from the
    # card's own raw score, so a balanced regional verdict reads NEUTRAL 50/50
    # instead of a forced 51/49 lean.
    result["display"] = to_display(
        _display_score_arg, card.bias, card.confidence,
        tie_break=(card.bias == "NEUTRAL" or abs(float(card.raw_score)) < EPS),
        evidence_bull=_bull_w if card.bias == "NEUTRAL" else None,
        evidence_bear=_bear_w if card.bias == "NEUTRAL" else None,
    )
    return result


def build_all_equity_cards(all_signals: Sequence[WeightedSignal],
                           now: datetime | None = None) -> dict[str, dict]:
    """Build regional equity payloads for US, EUROPE, and ASIA from one pass."""
    return {
        sess.value: to_payload(build_equity_card(all_signals, now=now, session=sess))
        for sess in (SessionName.US, SessionName.EUROPE, SessionName.ASIA)
    }