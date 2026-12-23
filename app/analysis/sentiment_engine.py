"""
SENTIMENT AGGREGATOR (items 2 + 6 + 7 + 10).

WHAT THIS REPLACES
------------------
The old engine ended with:

    label = Direction.BULLISH if net >= 0 else Direction.BEARISH

That forced a directional answer out of EVERY input, including an empty one,
and the forced 100% bull/bear split made a coin-flip look confident.

THE NEW CONTRACT
----------------
    score      -100 .. +100   signed, continuous, honest about magnitude
    confidence   0 .. 1       how much the evidence actually supports it
    bias       BULLISH | BEARISH | NEUTRAL   three-state intraday verdict

THREE-STATE NEUTRAL / NO SIGNAL CONTRACT
----------------------------------------
Empty windows, purely directionless (NEUTRAL/MIXED) news, sub-floor thin
evidence (< MIN_TOTAL_WEIGHT), and balanced/conflicting directional evidence
inside +/- EPS explicitly report ``Bias.NEUTRAL`` with ``score = 0.0`` and
``stale = False`` instead of guessing via a default bullish bias, forced
tie-break, or carrying forward an old bias.

FINAL WEIGHT FORMULA (item 6 - one magnitude, one event weight)
-------------------------------------------------------------
    magnitude    = ONE measured cue score + ONE event-type weight
                   (previously counted three times: strength, persistence and
                   importance were all derived from the same cue total)

    decay        = 0.5 ** (age_hours / half_life(tier, asset))   <- item 7
                  (tier half-lives from config.TIER_HALF_LIVES, scaled by
                   config.ASSET_DECAY_MULTIPLIER - see decay_weight())

     weight       = decay
                  x relevance          (already independent of the cue score)
                  x persistence        (derived from EVENT TYPE, not the cue
                                       total, so it is not a second copy of
                                       magnitude)
                  x source_quality
                  x session_multiplier
                  x corroboration      (one cluster = one vote, item 4)

     contribution = weight x strength_multiplier x direction_sign

     score        = 100 * (bull - bear) / (bull + bear)        -> -100..+100

     confidence   = f(conviction, breadth, agreement, certainty), gated so a
                    thin or conflicted read can never report high confidence.

   IMPACT GATE (config.only_high_impact_counts, default on)
     A signal whose impact band is not VERY_HIGH/HIGH gets weight 0 at the ONE
     choke point (_signal_weight), so it never enters bull/bear, never appears
     in the driver boxes, never feeds the burst bonus or the tie-break. The
     bullish/bearish split and the drivers on a card therefore come from
     high-impact news alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
import re

from app.analysis.text_match import contains_cue
from app.config import settings
from app.logging_conf import get_logger
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
    SessionName,
    Verification,
)
from app.utils import timeutils as T
from app.utils.timestamp_parse import age_hours

log = get_logger(__name__)


def _current_market_day_key() -> str:
    """Return the current trading day as a string key (e.g., '2026-10-07')."""
    return T.market_today().isoformat()


def _maybe_reset_bias_history() -> None:
    """Reset _LAST_BIAS and _LAST_FLIP_TIME if the trading day has changed."""
    global _LAST_BIAS_DAY_KEY
    current_day = _current_market_day_key()
    if _LAST_BIAS_DAY_KEY is None:
        _LAST_BIAS_DAY_KEY = current_day
        return
    if _LAST_BIAS_DAY_KEY != current_day:
        log.info("Trading day changed from %s to %s - resetting bias history",
                 _LAST_BIAS_DAY_KEY, current_day)
        _LAST_BIAS.clear()
        _LAST_FLIP_TIME.clear()
        _LAST_BIAS_DAY_KEY = current_day


class Bias(str, Enum):
    """Three-state intraday bias emitted by the sentiment engine."""

    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


# API is a private industry estimate, whereas EIA is the official weekly figure.
API_INVENTORY_MULTIPLIER = 0.60

STRENGTH_MULT = {
    ImpactStrength.VERY_HIGH: 1.00,
    ImpactStrength.HIGH: 0.72,
    ImpactStrength.MEDIUM: 0.45,
    ImpactStrength.LOW: 0.20,
}

# --- Step 4f: asset-sensitivity fallbacks ---------------------------------
# Used by _signal_weight when a headline's event types are known but tell us
# nothing about how strongly this asset transmits.
#
# ASSET_SENSITIVITY_UNKNOWN is the value applied when detect_event_types
# returns NOTHING. The old code used 1.0 - full transmission weight - so a
# headline whose mechanism could not be identified scored exactly like one the
# map records as a direct, high-magnitude driver of that asset.
# 0.5 is the "no opinion" default: enough to carry a genuine lean, not enough
# to amplify unidentifiable noise.
ASSET_SENSITIVITY_UNKNOWN = 0.5

# Event types exempt from the asset-sensitivity scaling, because they describe
# money moving into or out of the instrument ITSELF rather than a macro
# transmission channel. A gold-ETF flow headline should not be discounted by
# gold's real-yield sensitivity: that magnitude describes a different
# mechanism. Step 4f widened this from the previous {BTC_ETF_FLOW,
# GOLD_ETF_FLOW} to cover every *_ETF_FLOW*, *_ETF_FLOW_IN, *_ETF_FLOW_OUT and
# INDEX_FLOW variant.
_FLOW_SENSITIVITY_EXEMPT = {
    "BTC_ETF_FLOW", "GOLD_ETF_FLOW",
    "GOLD_ETF_FLOW_IN", "GOLD_ETF_FLOW_OUT",
    "BTC_ETF_FLOW_IN", "BTC_ETF_FLOW_OUT",
    "INDEX_FLOW",
}

# --- impact gate (config.only_high_impact_counts) -------------------------
# The ONE rule for which news may reach a card: with the gate on, only the two
# top bands are admissible. MEDIUM (0.45) and LOW (0.20) used to contribute at
# a reduced scale; they are now dropped at the weight choke point, so they can
# never enter the bullish/bearish totals, the driver boxes, the news-velocity
# burst bonus or the tie-break. Set the flag false to restore the old scaled
# behaviour everywhere without touching this module again.
STRENGTH_GATE = frozenset({ImpactStrength.VERY_HIGH, ImpactStrength.HIGH})


def _passes_impact_gate(s: WeightedSignal) -> bool:
    """False when a signal's impact band may not reach any card."""
    if not settings.only_high_impact_counts:
        return True
    return s.strength in STRENGTH_GATE


QUALITY_MULT = {
    "TIER_1_OFFICIAL": 1.00,
    "TIER_2_MAJOR": 1.00,
    "TIER_3_CRYPTO": 1.00,
    "TIER_4_OTHER": 1.00,
}

# Earnings mega-cap name patterns (Item 6).
# Compiled once at module load from settings.
_earnings_mega_cap_names = [n.strip().lower() for n in settings.earnings_mega_cap_names.split(",")]
_EARNINGS_MEGA_CAP_PATTERNS = [
    re.compile(rf"(?<!\w){re.escape(name)}(?!\w)") for name in _earnings_mega_cap_names
]

# ---------------------------------------------------------------------------
# BINARY BIAS (label = sign of the net news score)
# ---------------------------------------------------------------------------
# The ONE named constant for "no trustworthy sign". Inside +/- EPS the tie is
# broken by the side of the highest-weight, newest directional signal instead
# of withholding a verdict. Mirrors the old settings.bias_min_abs_score floor
# (12.0), so borderline calls flip exactly where the NO_BIAS gate used to
# withhold them - the value is owned here, not re-read per call.
EPS = 12.0

# Used only when there are no signals, no history AND no newest article:
# a documented constant, never a silent coin flip. Strictly directional.
DEFAULT_BIAS = Bias.NEUTRAL

# The ONE lean a tie-break verdict is allowed to show: +/- TIEBREAK_LEAN maps
# to a 51/49 split (bull_pct = round(50 + score / 2)), so a call the engine
# could only reach by breaking a tie reads as a weak call, not a strong one.
TIEBREAK_LEAN = 2.0

# A tie-break is the weakest call the engine can make, so its confidence is
# capped low: the payload keeps saying "weak" next to the label.
TIEBREAK_MAX_CONFIDENCE = 0.30

# Minimum total directional weight (bull + bear) to run the FULL verdict path
# (sign-of-score bias plus the flip / stability machinery). Below this the
# evidence is too thin for that path, so compute() takes the weak-evidence
# branch instead: a binary bias chosen from the same totals with confidence
# capped low. The weighted lean is still PUBLISHED as the score there (see the
# branch), so the gate selects the bias path - it never zeroes the score.
MIN_TOTAL_WEIGHT = 0.10

# Minimum confidence before a computed flip is allowed (Item 5).
# When confidence is below this, a flip is refused and the previous bias is held.
# DAY TRADING: lower threshold for faster flips (was 0.35)
FLIP_MIN_CONFIDENCE = 0.30


def confidence_label_for(conf: float, low_quality: bool) -> str:
    """
    Map confidence to a label.

    LOW   if low_quality (bias held or tie-broken) or conf < 0.30
    MEDIUM if conf < 0.55
    HIGH  otherwise
    """
    if low_quality or conf < 0.30:
        return "LOW"
    if conf < 0.55:
        return "MEDIUM"
    return "HIGH"


def payload_score(raw_score: float, bias) -> float:
    """
    The score a payload may show for ``bias``.

    Returns ``0.0`` when ``bias`` is ``NEUTRAL`` (or legacy ``NO_BIAS``) so a
    no-signal or conflicting-evidence verdict always publishes an exact 0.0
    score while keeping ``raw_score`` for audit logging. Otherwise returns the
    raw net score unchanged.
    """
    bias_val = getattr(bias, "value", bias)
    if str(bias_val).upper() in ("NEUTRAL", "NO_BIAS"):
        return 0.0
    return float(raw_score)

# Task 8: stability (no whipsaw) constants.
from app.config import settings

# IMPROVEMENT 6: anti-whipsaw cooling period after a flip.
# After a bias flips, the market needs COOLING_MINUTES before another flip is
# allowed, and during that window the score must clear by COOLING_MARGIN (12,
# wider than the normal FLIP_MARGIN of 8) so a re-test of the old level does
# not immediately flip it back. The Tier-1 override still bypasses this
# entirely - it is checked first in _should_flip() and returns immediately.
# DAY TRADING: shorter cooling period (was 30/25)
COOLING_MINUTES = settings.COOLING_MINUTES if hasattr(settings, 'COOLING_MINUTES') else 10
COOLING_MARGIN = settings.COOLING_MARGIN if hasattr(settings, 'COOLING_MARGIN') else 12

FLIP_MARGIN = settings.FLIP_MARGIN if hasattr(settings, 'FLIP_MARGIN') else 8.0
FLIP_HOLD_MINUTES = settings.FLIP_HOLD_MINUTES if hasattr(settings, 'FLIP_HOLD_MINUTES') else 5

# Last published bias per state key: the asset symbol ("GOLD" ...) or
# "EQUITY:<region>" for the session-aware equity card, so a signal-free poll
# can carry the previous verdict forward instead of inventing one.
_LAST_BIAS: dict[str, Bias] = {}

# Last flip timestamp per state key (for FLIP_HOLD_MINUTES enforcement).
_LAST_FLIP_TIME: dict[str, datetime] = {}

# Day key for the current trading day (market timezone date).
# Used to auto-reset bias history at the start of each new trading day.
_LAST_BIAS_DAY_KEY: str | None = None


def remember_bias(key: str, bias: Bias) -> None:
    """Record a published bias under ``key`` for later carry-forward."""
    _LAST_BIAS[key] = bias


def recall_bias(key: str) -> Bias | None:
    """The last bias published under ``key``; None when there is no history."""
    return _LAST_BIAS.get(key)


def _recall_flip_time(key: str) -> datetime | None:
    """The last time a bias flip occurred for this key."""
    return _LAST_FLIP_TIME.get(key)


def _record_flip_time(key: str, now: datetime) -> None:
    """Record a bias flip time for this key."""
    _LAST_FLIP_TIME[key] = now


def clear_bias_history() -> None:
    """Drop all carry-forward history (test isolation / cold restarts)."""
    _LAST_BIAS.clear()
    _LAST_FLIP_TIME.clear()


def warm_bias_history(rows: dict[str, str]) -> None:
    """Load last real biases (asset -> 'BULLISH'/'BEARISH') into
    memory, without overwriting any existing entry."""
    for asset, bias_str in rows.items():
        if bias_str not in ("BULLISH", "BEARISH"):
            continue
        _LAST_BIAS.setdefault(asset, Bias(bias_str))


def _ensure_aware(dt: datetime | None) -> datetime | None:
    """Force a datetime to aware UTC.

    SQLite strips ``tzinfo`` on write and read, so a ``published_at`` that was
    stored aware comes back naive. Subtracting a naive value from an aware
    ``now`` raises TypeError. This helper makes every comparison/subtraction
    safe regardless of what the database handed back.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _has_fresh_tier1_opposite(relevant: Sequence[WeightedSignal],
                               current_bias: Bias,
                               now: datetime | None) -> bool:
    """
    Check if there's a fresh Tier 1 signal pointing opposite to current bias.

    A "fresh" Tier 1 signal is one published within the last hour.
    """
    if now is None:
        return False
    cutoff = now - timedelta(hours=1)
    for s in relevant:
        if s.published_at is None or _ensure_aware(s.published_at) < cutoff:
            continue
        if event_tier(s) != "TIER_1":
            continue
        # Check if this signal points opposite to current bias
        signal_bias = _directional_bias(s.direction)
        if signal_bias is not None and signal_bias != current_bias:
            return True
    return False


def _should_flip(bull: float, bear: float, current_bias: Bias,
                 relevant: Sequence[WeightedSignal],
                 now: datetime | None,
                 key: str,
                 flip_margin_override: float | None = None,
                 event_risk: bool = False) -> tuple[bool, Bias]:
    """
    Determine if bias should flip based on stability rules.

    ``flip_margin_override`` widens the required score margin when a
    contradiction has been detected (both sides heavily weighted): the
    caller passes ``FLIP_MARGIN + 10`` in that case so a genuinely torn
    market cannot be flipped on noise. When None the module FLIP_MARGIN is
    used, unless a cooling period is active (IMPROVEMENT 6) in which case
    COOLING_MARGIN applies instead.

    Order of gates, earliest first:
      1. No current bias (first run) -> take the computed bias.
      2. No weight at all -> hold.
      3. Fresh Tier 1 opposite signal -> flip immediately, bypasses
         everything below including the cooling period.
      4. P6: event-risk gate -> refuse to flip when a high-impact release
         is imminent (unless already forced by Tier-1 above).
      5. Cooling period after a recent flip -> wider effective margin.
      6. Hold-time gate -> refuse to flip again inside FLIP_HOLD_MINUTES.
      7. Margin gate -> flip only when the score cleared by the margin.
    """
    # No current bias (first run) - take computed directional side or NEUTRAL.
    if current_bias is None:
        if bull > bear:
            return True, Bias.BULLISH
        if bear > bull:
            return True, Bias.BEARISH
        return True, Bias.NEUTRAL

    # Compute the score from current bull/bear weights
    total = bull + bear
    if total <= 0:
        return False, current_bias
    current_score = 100.0 * (bull - bear) / total

    # Check for fresh Tier 1 opposite signal (forces flip regardless of
    # margin/hold). This bypasses the cooling period below on purpose: a
    # confirmed official release is the one event that can flip immediately.
    if _has_fresh_tier1_opposite(relevant, current_bias, now):
        return True, Bias.BEARISH if current_bias is Bias.BULLISH else Bias.BULLISH

    # P6: event-risk flip suppression. When a high-impact release is imminent,
    # refuse to flip so the standing bias isn't whipsawed by pre-print noise.
    # Tier-1 forced flips above bypass this entirely.
    if event_risk:
        return False, current_bias

    # IMPROVEMENT 6: anti-whipsaw cooling period after a flip.
    # After a bias flips, the market needs COOLING_MINUTES before another
    # flip is allowed, and during that window the score must clear by
    # COOLING_MARGIN (25, wider than the normal FLIP_MARGIN of 15) so a
    # re-test of the old level does not immediately flip it back. The
    # Tier-1 override above still bypasses this entirely - it returned
    # before reaching this point.
    # _recall_flip_time may return an offset-naive datetime (e.g. stored via
    # datetime.now() when now was None). Coerce to aware UTC so subtracting it
    # from the aware ``now`` clock never raises TypeError. _ensure_aware is the
    # module's existing helper for exactly this class of tz-mismatch (see
    # _has_fresh_tier1_opposite and _age_hours).
    last_flip = _ensure_aware(_recall_flip_time(key))
    in_cooling = (
        last_flip is not None and
        now is not None and
        (now - last_flip).total_seconds() < COOLING_MINUTES * 60
    )

    if in_cooling:
        effective_margin = COOLING_MARGIN
    else:
        effective_margin = (flip_margin_override if flip_margin_override
                            is not None else FLIP_MARGIN)

    # Check hold time (skip for Tier 1 - already handled above)
    if last_flip is not None and now is not None:
        hold_elapsed = (now - last_flip).total_seconds() / 60.0
        if hold_elapsed < FLIP_HOLD_MINUTES:
            return False, current_bias

    # Check margin: score must have crossed zero by at least the margin.
    # The margin is on the score scale (-100..+100).
    if current_bias is Bias.BULLISH:
        if current_score <= -effective_margin:
            return True, Bias.BEARISH
    else:
        if current_score >= effective_margin:
            return True, Bias.BULLISH

    return False, current_bias


@dataclass
class WeightedSignal:
    """One event's contribution to one asset."""

    asset: Asset
    title: str
    direction: Direction
    strength: ImpactStrength = ImpactStrength.MEDIUM
    importance: EconomicImportance = EconomicImportance.MEDIUM
    published_at: datetime | None = None
    relevance: float = 0.0
    persistence: float = 0.5
    source_quality: str = "TIER_2_MAJOR"
    session_multiplier: float = 1.0
    is_primary: bool = True
    event_key: str = ""
    cluster_id: str = ""
    corroboration: float = 1.0
    category: NewsCategory = NewsCategory.OTHER
    reason: str = ""
    transmission: str = ""
    report_kind: ReportKind = ReportKind.GENERAL
    mode: str = "heuristic"
    # STEP 9.3: set by event_clustering._collapse_members when two readings of
    # the SAME event (one event_key) pointed in opposite directions and were
    # collapsed to a single vote. The signal survives with the dominant
    # direction, and this flag tells compute() the evidence behind it was split
    # so the verdict can be reported as low confidence rather than a call.
    contradiction_detected: bool = False
    # Task 3: surprise-size multiplier for ACTUAL scheduled-data reports
    # (release_surprise.surprise_weight). Constant 1.0 for every other
    # signal, so no existing behaviour changes.
    surprise_weight: float = 1.0
    # Section 7: silver's dual nature. PRECIOUS/INDUSTRIAL/BOTH/null, carried
    # through so the weight path can reward a characterised silver story.
    metal_character: str | None = None
    # Central bank speaker tier multiplier.
    speaker_tier: float = 1.0
    # Overnight admission freshness.
    age_reference_utc: datetime | None = None
    # Informational label only (e.g. "market closed" Fri 17:00-Sun 18:00 NY).
    market_label: str = ""

    # filled by compute()
    recency: float = 0.0
    final_weight: float = 0.0
    magnitude: float = 0.0
    contribution: float = 0.0


@dataclass
class Driver:
    """One headline's contribution, for the manual trader's audit trail."""

    title: str
    contribution: float
    direction: str
    weight: float
    market_label: str = ""


@dataclass
class SentimentResult:
    """One asset's verdict. Always directional (BULLISH or BEARISH).

    bull_weight / bear_weight (TASK 2) carry the aggregate totals, so the
    split of the evidence can be reconstructed after the fact. They are
    never read by the scoring path.
    """

    asset: Asset
    score: float = 0.0
    # The pre-clamp net score, for logging/audit only: `score` is what the
    # payload shows, so a tie-break can never contradict its own badge.
    raw_score: float = 0.0
    # TASK 2: the two aggregate totals, persisted so
    # r = min(bull,bear)/max(bull,bear) is recoverable from history. A net
    # score cannot be decomposed into its two sides, so without this the ratio
    # is unrecoverable for any past tick. DATA CAPTURE ONLY - nothing in the
    # scoring path reads these, so they cannot change a verdict.
    bull_weight: float = 0.0
    bear_weight: float = 0.0
    # Dampened score for display/cue strength. Computed as
    # raw * total_weight / (total_weight + k). Raw score is used for
    # bias labels, flip margin and stability-hold logic.
    damped_score: float = 0.0
    confidence: float = 0.0
    bias: Bias = Bias.NEUTRAL
    mode: str = "heuristic"
    drivers: list[Driver] = field(default_factory=list)
    conflict: Driver | None = None
    # The session this bias was computed for (P2: session-scoped bias).
    session: SessionName | None = None
    # P3: timeframe this bias covers: "intraday" (last 60 min), "session"
    # (since session open), or "day" (all today). Default "day".
    timeframe: str = "day"
    # Both sides, each capped at 3, for the dashboard's side-by-side boxes.
    # Additive only: `drivers` above still carries the single leading side and
    # `conflict` the single strongest opposing headline, so the decision log
    # and hit-rate tooling are unaffected.
    bull_drivers: list[Driver] = field(default_factory=list)
    bear_drivers: list[Driver] = field(default_factory=list)
    delta_60m: float = 0.0
    event_risk: bool = False
    event_risk_note: str = ""
    contributing_articles: int = 0
    contributing_clusters: int = 0
    # Kept for schema compatibility; NEUTRAL verdicts report stale=False.
    stale: bool = False
    # Number of signals that reached this asset in the window. 0 on a stale
    # (carried-forward) verdict - the point of stale is that nothing new was
    # seen. Mirrors contributing_articles on a fresh verdict.
    signal_count: int = 0
    # True when both sides are heavily weighted (bull > 80 and bear > 80):
    # the news is genuinely torn, so a flip is held to a wider margin.
    contradiction_detected: bool = False
    # News-velocity burst counts in the last 15 minutes: how many same-side
    # headlines landed together. 0 on a stale verdict. Exposed on the
    # dashboard so a reader can see the momentum behind the score.
    burst_bull: int = 0
    burst_bear: int = 0
    note: str = ""
    confidence_label: str = "LOW"
    market_label: str = ""


def decay_weight(published_at: datetime | None, tier: str,
                 now: datetime | None = None, asset: "Asset | None" = None,
                 event_type: str | None = None) -> float:
    """
    Exponential decay with a per-event-tier half-life (Task 5a + Steps 7/11).

    Tier 1 = 1.5h, Tier 2 = 1.25h, Tier 3 = 0.25h; the per-asset multiplier in
    config.ASSET_DECAY_MULTIPLIER is applied on top (bitcoin 1.25 for its 24/7
    clock). EQUITY is absent from the multiplier table on purpose - Step 6's
    Option A removed it, because the session-aware equity card applies its own
    multipliers and no longer routes through this function.

    Explicit half-life overrides per EventType (config.EVENT_HALF_LIFE_OVERRIDE)
    let FOMC, NFP, CPI, geopolitical escalation and similar events carry
    custom persistence independent of their tier.

        weight = 0.5 ** (age_hours / half_life)

    Items older than settings.trading_day_cutoff_hours get weight = DECAY_FLOOR
    (0.05 = 5% residual), not zero, so stale news fades instead of vanishing.

    ``published_at=None`` also returns DECAY_FLOOR; those rows are never
    admitted by ingest, so they should not reach this function at all.

    STEP 11: this docstring used to say "Tier 1 ~90min, Tier 2 ~45min,
    Tier 3 ~15min". Those were the DAY-TRADING values from before the
    2026-10-13 retune; the real half-lives have been 1.5/0.75/0.25h since then
    and 1.5/1.25/0.25h since Step 7. Reading the docstring instead of config
    would have mis-dimensioned every decay calculation.
    """
    from app.config import (ASSET_DECAY_MULTIPLIER, TIER_HALF_LIVES,
                            EVENT_HALF_LIFE_OVERRIDE, DECAY_FLOOR,
                            TRADING_DAY_CUTOFF_HOURS, settings)

    # Step 7: Check for event-specific half-life override first
    if event_type is not None:
        half_life = EVENT_HALF_LIFE_OVERRIDE.get(event_type)
        if half_life is None:
            half_life = TIER_HALF_LIVES.get(tier, 2.0)
    else:
        half_life = TIER_HALF_LIVES.get(tier, 2.0)
    if asset is not None:
        half_life *= ASSET_DECAY_MULTIPLIER.get(
            getattr(asset, "name", str(asset)), 1.0)
    half_life = max(0.1, float(half_life))

    if published_at is None:
        # Step 7: Missing timestamp -> flag as UNVERIFIED, return floor weight
        return DECAY_FLOOR
    hours = _age_hours(published_at, now)
    if hours < 0:
        return 1.0  # within clock skew: treat as brand new
    cutoff = getattr(settings, 'trading_day_cutoff_hours', 2.0)
    if hours >= cutoff:
        return DECAY_FLOOR  # Step 7: floor instead of hard zero
    return max(DECAY_FLOOR, min(1.0, 0.5 ** (hours / half_life)))


def _age_hours(published_at: datetime, now: datetime | None = None) -> float:
    # Coerce a naive ``now`` (the in-process default from ``datetime.utcnow()``)
    # to aware UTC before subtracting: ``published_at`` is stored as aware, so
    # subtracting two naive values raised TypeError whenever a caller passed
    # an aware clock and the default kicked in.
    if now is not None and now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return age_hours(published_at, now=now) or 0.0


def _now_aware(now: datetime | None) -> datetime:
    """The effective clock for this tick, always aware UTC.

    When ``now`` is not supplied the default is taken from
    ``app.utils.timestamp_parse.datetime`` rather than this module's own
    ``datetime``: the test suite monkeypatches that module's clock, and the
    old ``datetime.utcnow()`` default bypassed it, which aged every test
    signal past the trading-day cutoff and silently zeroed the score.
    """
    if now is None:
        from app.utils import timestamp_parse as tp
        now = tp.datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now


_COMMENTARY_OR_SPEECH_RE = re.compile(
    r"(?:\b(?:fed|fomc|ecb|boe|boj|pboc|rba)'?s\s+\w+)|"
    r"\b(?:says?|said|warns?|warned|argues?|argued|comments?|commentary|"
    r"remarks?|speech|preview|outlook|forecast|opinion|expects?|expected|"
    r"could|may|might)\b",
    re.IGNORECASE,
)

_OFFICIAL_DECISION_CUE_RE = re.compile(
    r"\b(?:hikes?|hiked|cuts?|cut|holds?|held|keeps?|kept|leaves?|left|"
    r"delivers?|delivered|announces?|announced|agrees?|agreed|extends?|"
    r"extended|raises?|raised|maintains?|maintained)\b",
    re.IGNORECASE,
)

_RESULT_RELEASE_WORDS = (
    "beats", "beat", "misses", "missed", "miss", "tops", "topped",
    "exceeds", "exceeded", "falls short", "fall short", "than expected",
)


def _is_official_release_or_decision(s: WeightedSignal) -> bool:
    """True only for actual data releases or confirmed official policy/OPEC/geo decisions.

    Excludes previews (ReportKind.PREP), rumours (Verification.UNVERIFIED),
    analyst commentary/forecasts (TIER_3), and central-banker speeches.
    """
    from app.analysis.cue_rules import detect_verification

    if s.report_kind is ReportKind.PREP:
        return False
    if detect_verification(s.title) is Verification.UNVERIFIED:
        return False
    if event_tier(s) == "TIER_3":
        return False
    if s.report_kind is ReportKind.ACTUAL:
        return True

    title = (s.title or "").lower()
    if any(contains_cue(title, w) for w in _RESULT_RELEASE_WORDS):
        return s.importance in (EconomicImportance.VERY_HIGH, EconomicImportance.HIGH)
    if _COMMENTARY_OR_SPEECH_RE.search(title):
        # Allow if it explicitly reports an official policy/OPEC action rather
        # than a speaker quote (e.g. avoid excluding "ECB hikes" vs "Fed's Waller says")
        if re.search(r"\b(?:fed|ecb|boe|boj)'s\s+\w+", title) or re.search(
            r"\b(?:says?|said|warns?|warned|argues?|comments?|remarks?|speech)\b",
            title,
        ):
            return False
    return (
        s.importance in (EconomicImportance.VERY_HIGH, EconomicImportance.HIGH)
        and bool(
            _OFFICIAL_DECISION_CUE_RE.search(title)
            or s.category is NewsCategory.GEOPOLITICS
        )
    )


def _eligible_event_half_life_override(
    s: WeightedSignal,
    detected: Sequence,
) -> str | None:
    """Return the longest-lived override EventType name if ``s`` is eligible."""
    from app.config import EVENT_HALF_LIFE_OVERRIDE

    if not detected or not _is_official_release_or_decision(s):
        return None
    best_name: str | None = None
    best_hl = 0.0
    for et in detected:
        name = getattr(et, "value", str(et))
        hl = EVENT_HALF_LIFE_OVERRIDE.get(name)
        if hl is not None and hl > best_hl:
            best_hl = float(hl)
            best_name = name
    return best_name


_COUNTRY_REGION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\w)(?:u\.s\.a?|us|united states|american|bls)(?!\w)", re.IGNORECASE), "US"),
    (re.compile(r"(?<!\w)(?:u\.k\.|uk|united kingdom|britain|british|ons)(?!\w)", re.IGNORECASE), "UK"),
    (re.compile(r"(?<!\w)(?:eurozone|euro area|eu)(?!\w)", re.IGNORECASE), "EU"),
    (re.compile(r"(?<!\w)(?:germany|german)(?!\w)", re.IGNORECASE), "DE"),
    (re.compile(r"(?<!\w)(?:france|french)(?!\w)", re.IGNORECASE), "FR"),
    (re.compile(r"(?<!\w)(?:canada|canadian)(?!\w)", re.IGNORECASE), "CA"),
    (re.compile(r"(?<!\w)(?:australia|australian)(?!\w)", re.IGNORECASE), "AU"),
    (re.compile(r"(?<!\w)(?:switzerland|swiss)(?!\w)", re.IGNORECASE), "CH"),
    (re.compile(r"(?<!\w)(?:japan|japanese|tokyo)(?!\w)", re.IGNORECASE), "JP"),
    (re.compile(r"(?<!\w)(?:china|chinese)(?!\w)", re.IGNORECASE), "CN"),
    (re.compile(r"(?<!\w)(?:india|indian)(?!\w)", re.IGNORECASE), "IN"),
)


def _extract_release_region(title: str) -> str:
    """Extract normalized country/region code so UK CPI never replaces US CPI."""
    for pat, code in _COUNTRY_REGION_PATTERNS:
        if pat.search(title):
            return code
    return "GLOBAL"


def _release_subscope(title: str) -> str:
    if re.search(r"\bsupercore\b|super-core", title):
        return "SUPERCORE"
    if re.search(r"\bcore\b|ex[-\s]*(?:food|energy)", title):
        return "CORE"
    return "HEADLINE"


def _release_series_key(s: WeightedSignal) -> str | None:
    """Canonical (series, country, subscope) key so a newer release supersedes ONLY the same series & country."""
    if not _is_official_release_or_decision(s):
        return None
    title = (s.title or "").lower()
    reg = _extract_release_region(title)
    scope = _release_subscope(title)

    if re.search(r"\b(?:core\s+|supercore\s+)?cpi\b|consumer price", title):
        return f"SERIES:CPI:{reg}:{scope}"
    if re.search(r"\b(?:core\s+)?pce\b", title):
        return f"SERIES:PCE:{reg}:{scope}"
    if re.search(r"\b(?:core\s+)?ppi\b|producer price", title):
        return f"SERIES:PPI:{reg}:{scope}"
    if re.search(r"\b(?:nonfarm|non-farm|nfp)\b|\bpayrolls?\b", title):
        return f"SERIES:NFP:{reg}"
    if re.search(r"\bunemployment rate\b|\bjobless claims\b", title):
        return f"SERIES:JOBS_CLAIMS:{reg}"
    if re.search(r"\bgdp\b", title):
        return f"SERIES:GDP:{reg}"
    if re.search(r"\b(?:fomc|federal reserve|\bfed\b)\b", title) and _OFFICIAL_DECISION_CUE_RE.search(title):
        return "SERIES:CB:FED"
    if re.search(r"\b(?:ecb|european central bank)\b", title) and _OFFICIAL_DECISION_CUE_RE.search(title):
        return "SERIES:CB:ECB"
    if re.search(r"\b(?:boe|bank of england)\b", title) and _OFFICIAL_DECISION_CUE_RE.search(title):
        return "SERIES:CB:BOE"
    if re.search(r"\b(?:boj|bank of japan)\b", title) and _OFFICIAL_DECISION_CUE_RE.search(title):
        return "SERIES:CB:BOJ"
    if re.search(r"\bopec\+?\b", title) and _OFFICIAL_DECISION_CUE_RE.search(title):
        return "SERIES:OPEC"
    if re.search(r"\beia\b.*\b(?:crude|inventory|inventories|stocks)\b", title):
        return "SERIES:EIA_CRUDE"
    return None


def _superseded_signal_ids(signals: Sequence[WeightedSignal]) -> set[int]:
    """Keep strictly ONE active release vote per (asset, series, country, subscope).

    A newer release supersedes older ones; same-moment MoM/YoY or multi-wire
    reports of the same series keep the single highest-scoring print so one
    release counts once without dropping Headline vs Core at ingest.
    """
    best_by_series: dict[tuple[Asset, str], tuple[datetime, float, int]] = {}
    keyed: list[tuple[int, Asset, str]] = []
    for s in signals:
        if s.published_at is None:
            continue
        series = _release_series_key(s)
        if series is None:
            continue
        ts = _ensure_aware(s.published_at)
        rank = (ts, float(s.relevance or 0.0), id(s))
        group = (s.asset, series)
        keyed.append((id(s), s.asset, series))
        prev = best_by_series.get(group)
        if prev is None or (rank[0], rank[1]) > (prev[0], prev[1]):
            best_by_series[group] = rank

    return {
        sig_id
        for sig_id, asset, series in keyed
        if sig_id != best_by_series[(asset, series)][2]
    }


def event_tier(s: WeightedSignal) -> str:
    """Tier key from the EVENT (importance + category + report_kind).

    TIER_1: VERY_HIGH importance, ACTUAL_DATA for CPI/PPI/PCE/NFP/FOMC/rate
      decisions, confirmed geopolitical shocks, ETF flow data.
    TIER_2: central-bank speeches / secondary data / official statements.
    TIER_3: analyst opinion / previews / commentary / forecasts.
    Reads existing fields only; no new classifier lives here.
    """
    from app.analysis.cue_rules import detect_verification

    if s.report_kind is ReportKind.ACTUAL:
        return "TIER_1"
    if detect_verification(s.title) is Verification.UNVERIFIED:
        return "TIER_3"
    if s.importance is EconomicImportance.VERY_HIGH:
        return "TIER_1"
    if s.category in (NewsCategory.BITCOIN_ETF_FLOWS, NewsCategory.ETF_FLOWS):
        return "TIER_1"
    if s.category is NewsCategory.GEOPOLITICS:
        return ("TIER_1" if s.importance is EconomicImportance.HIGH
                else "TIER_2")
    title = (s.title or "").lower()
    
    # Result words that indicate a factual data release (beats/misses) - if present,
    # "forecast"/"forecasts" should NOT be treated as opinion words.
    result_words = ("beats", "beat", "misses", "missed", "miss", "tops", "topped",
                    "exceeds", "exceeded", "falls short", "fall short", "below", "above",
                    "than expected", "vs", "versus")
    has_result_word = any(contains_cue(title, w) for w in result_words)
    
    opinion_words = ("analyst", "opinion", "preview", "commentary",
                     "forecast", "comment", "outlook")
    if has_result_word:
        # Ignore "forecast"/"forecasts" for is_opinion test only
        opinion_words = tuple(w for w in opinion_words if w not in ("forecast", "forecasts"))
    
    is_opinion = any(contains_cue(title, k) for k in opinion_words)
    if is_opinion or s.report_kind is ReportKind.PREP:
        return "TIER_3"
    if s.importance in (EconomicImportance.HIGH, EconomicImportance.MEDIUM):
        return "TIER_2"
    return "TIER_3"


def _signal_weight(s: WeightedSignal, now: datetime | None) -> float:
    """The single final weight for one signal.

    FINAL WEIGHT FORMULA (Task 4b + 5a):
        weight = decay * relevance * persistence * source_quality
               * session * corroboration * surprise * tier(event)
        where tier(event) = TIER_MULTIPLIERS[event_tier(s)]
        (possibly x RUMOR_MULTIPLIER / CONFIRMED_BOOST).
        decay = 0.5 ** (age_hours / (TIER_HALF_LIVES[tier] * ASSET_DECAY_MULTIPLIER[asset])),
        tier = event_tier(s) in {TIER_1, TIER_2, TIER_3},
        age_hours >= TRADING_DAY_CUTOFF_HOURS -> weight = 0.
    Importance feeds the tier once via event_tier() and is never
    multiplied separately here. Source quality (QUALITY_MULT, 0.9..1.0)
    is an independent trust factor, never the tier.
    """
    # Impact gate, BEFORE any other factor: a MEDIUM/LOW impact signal may not
    # reach a card at all. Returning 0.0 makes every caller drop the signal -
    # _aggregate() skips weight <= 0, so it never enters bull/bear, never
    # lands in bull_items/bear_items (hence no driver), and neither
    # _tie_break_bias() nor _delta_60m() can resurrect it.
    if not _passes_impact_gate(s):
        return 0.0

    # Coerce a naive ``now`` to aware UTC: ``published_at`` is stored aware,
    # so a naive clock made the age subtraction raise TypeError and silently
    # skipped the freshness weighting below.
    if now is not None and now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    from app.analysis.cue_rules import detect_verification
    from app.analysis.release_surprise import MAX_SURPRISE_WEIGHT
    from app.analysis.transmission_map import (
        EventType,
        detect_event_types,
        allows_precious_metal_geopolitics,
        conflict_fighting_key,
        has_oil_geopolitical_link,
        is_routine_battlefield_update,
        oil_tightness_allowed,
        transmission,
    )
    from app.config import (
        CONFIRMED_BOOST,
        RUMOR_MULTIPLIER,
        TIER_MULTIPLIERS,
    )

    # Task 5a: decay uses the event-tier half-life (TIER_1~1.5h, TIER_2~0.75h,
    # TIER_3~0.25h) scaled by the per-asset multiplier, with
    # TRADING_DAY_CUTOFF_HOURS giving weight 0. An overnight-admitted signal
    # ages from its reference (the brief's judgment moment), not from the
    # publication time the laptop slept through.
    tier_key = event_tier(s)
    published_ref = s.age_reference_utc or s.published_at
    detected_for_hl = detect_event_types(s.title, s.category)
    hl_event = _eligible_event_half_life_override(s, detected_for_hl)
    decay = decay_weight(
        published_ref, tier_key, now, asset=s.asset, event_type=hl_event,
    )
    rel = max(0.0, min(1.0, s.relevance))
    per = max(0.05, min(1.0, s.persistence))
    qual = QUALITY_MULT.get((s.source_quality or "").upper(), 0.90)
    if s.category is NewsCategory.BITCOIN_ETF_FLOWS:
        qual = 1.0
    sess = max(0.5, min(1.5, s.session_multiplier))
    # BTC-specific session multiplier (24/7 volume awareness)
    if s.asset is Asset.BITCOIN and s.published_at is not None:
        hour_utc = _ensure_aware(s.published_at).hour
        # Asian session (00-08 UTC): lower vol, fade moves
        if 0 <= hour_utc < 8:
            sess *= 0.85
        # London open (08-12): high vol, respect moves
        elif 8 <= hour_utc < 12:
            sess *= 1.15
        # NY open (13-21): highest vol, strongest signals
        elif 13 <= hour_utc < 21:
            sess *= 1.25
        # NY close/Asian pre-open (21-24): fading vol
        else:
            sess *= 0.95
    if is_routine_battlefield_update(s.title):
        return 0.0
    corr = max(1.0, float(s.corroboration or 1.0))
    if conflict_fighting_key(s.title, s.category) is not None:
        # Repeated reports on the same fighting must count once.
        corr = 1.0
    surprise = max(0.0, min(MAX_SURPRISE_WEIGHT, float(s.surprise_weight or 0.0)))

    # Section 7: silver's dual nature. A characterised XAGUSD story earns a
    # small boost on top of everything else: PRECIOUS and INDUSTRIAL each
    # multiply by 1.10, BOTH (the headline drives both channels at once)
    # stays at 1.0, and an uncharacterised item (null) is unchanged.
    metal_mult = 1.0
    if s.asset is Asset.SILVER and s.metal_character:
        metal_mult = 1.10 if s.metal_character in ("PRECIOUS", "INDUSTRIAL") else 1.0

    # Task 4b: the tier comes from the EVENT (event_tier above), never from
    # the outlet. QUALITY_TO_TIER is gone; importance feeds the tier once.
    tier = TIER_MULTIPLIERS.get(event_tier(s), 0.45)
    # Task 3: verification comes from the headline. Unverified/rumor items
    # (e.g. "may", "reportedly", "sources say") weigh less; confirmed items
    # are slightly boosted. Named multipliers, one application each.
    from app.analysis import text_quality as tq

    if detect_verification(s.title) is Verification.UNVERIFIED:
        tier *= RUMOR_MULTIPLIER
    elif detect_verification(s.title) is Verification.CONFIRMED:
        cert = tq.certainty_multiplier(s.title)
        if cert < 1.0:
            tier *= min(RUMOR_MULTIPLIER, cert)
        else:
            tier *= CONFIRMED_BOOST

    # Earnings mega-cap / unnamed multiplier (Item 6).
    # Detect event types from the headline and category.
    earnings_event_types = {"EARNINGS_BEAT", "EARNINGS_MISS", "GUIDANCE_RAISED", "GUIDANCE_CUT"}
    flow_event_types = _FLOW_SENSITIVITY_EXEMPT
    detected = detect_event_types(s.title, s.category)
    earnings_mult = 1.0
    if any(et.value in earnings_event_types for et in detected):
        lowered = (s.title or "").lower()
        if any(p.search(lowered) for p in _EARNINGS_MEGA_CAP_PATTERNS):
            earnings_mult = settings.earnings_mega_cap_mult
        else:
            earnings_mult = settings.earnings_unnamed_mult

    # Asset sensitivity based on transmission map magnitude.
    #
    # STEP 4f (second half): when NO usable event type is detected, the old
    # code fell back to 1.0 - FULL transmission weight. A headline whose
    # mechanism could not be identified therefore scored exactly like one the
    # map knows is a direct, high-magnitude driver of that asset. It now falls
    # back to ASSET_SENSITIVITY_UNKNOWN (0.5), which is the "no opinion"
    # default: enough to carry a genuine lean, not enough to amplify noise.
    #
    # STEP 4f (first half): the skip list is widened from
    # {BTC_ETF_FLOW, GOLD_ETF_FLOW} to EVERY *_ETF_FLOW* and *_ETF_FLOW_IN /
    # *_ETF_FLOW_OUT plus INDEX_FLOW. A direct flow headline is a statement
    # about money into or out of the instrument itself - it should not be
    # discounted by the asset's macro sensitivity, which for gold is driven by
    # real yields. Before this, a gold-ETF flow headline was penalised by the
    # very factor that describes a different transmission channel.
    #
    # Events with sign 0 (GENERAL_MACRO and similar) must never be scaled:
    # they are directionless by construction, and max_m only ever considers
    # non-zero-sign entries for exactly that reason.
    flow_event_types = _FLOW_SENSITIVITY_EXEMPT
    asset_sensitivity = ASSET_SENSITIVITY_UNKNOWN
    if detected:
        # Separate earnings, flow, and nonzero non-earnings/non-flow events
        has_earnings = any(et.value in earnings_event_types for et in detected)
        has_flow = any(et.value in flow_event_types for et in detected)
        has_geo_event = any(
            et in (EventType.GEOPOLITICAL_RISK, EventType.GEOPOLITICAL_DEESCALATION)
            for et in detected
        )
        has_non_geo_equity = any(
            et not in (
                EventType.GENERAL_MACRO,
                EventType.GEOPOLITICAL_RISK,
                EventType.GEOPOLITICAL_DEESCALATION,
            )
            and et.value not in _FLOW_SENSITIVITY_EXEMPT
            and transmission(et, Asset.EQUITY).sign != 0
            for et in detected
        )
        has_equity_geo = (
            s.asset is Asset.EQUITY
            and (
                s.category is NewsCategory.GEOPOLITICS
                or (has_geo_event and not has_non_geo_equity)
            )
        )
        if has_earnings or has_flow or has_equity_geo:
            # earnings/flow or EQUITY geopolitics (discount geopolitics once only)
            asset_sensitivity = 1.0
        else:
            # Look at nonzero events only (sign != 0)
            lowered_title = (s.title or "").lower()
            nonzero = []
            for et in detected:
                if transmission(et, s.asset).sign == 0:
                    continue
                if s.asset is Asset.OIL:
                    if (et in (EventType.GEOPOLITICAL_RISK, EventType.GEOPOLITICAL_DEESCALATION)
                            and not has_oil_geopolitical_link(lowered_title)):
                        continue
                    if et is EventType.OIL_SUPPLY_TIGHTNESS and not oil_tightness_allowed(lowered_title):
                        continue
                if (s.asset in (Asset.GOLD, Asset.SILVER)
                        and et is EventType.GEOPOLITICAL_RISK
                        and not allows_precious_metal_geopolitics(lowered_title)):
                    continue
                nonzero.append(et)
            if nonzero:
                # compute max magnitude among nonzero events
                max_m = 0.0
                for et in nonzero:
                    entry = transmission(et, s.asset)
                    # entry.sign != 0 guaranteed by filter
                    if entry.magnitude > max_m:
                        max_m = entry.magnitude
                if max_m > 0:
                    asset_sensitivity = min(1.0, max(0.3, max_m))
                else:
                    # All nonzero events have zero magnitude? Should not happen if magnitude >0 for sign!=0, but just in case.
                    asset_sensitivity = 1.0
            else:
                # Geopolitical events filtered out for OIL/GOLD/SILVER must contribute zero weight.
                if (
                    s.asset is Asset.OIL
                    and (s.category is NewsCategory.GEOPOLITICS
                         or any(et in (EventType.GEOPOLITICAL_RISK, EventType.GEOPOLITICAL_DEESCALATION) for et in detected))
                    and not has_oil_geopolitical_link(lowered_title)
                ):
                    return 0.0
                if (
                    s.asset in (Asset.GOLD, Asset.SILVER)
                    and EventType.GEOPOLITICAL_RISK in detected
                    and not allows_precious_metal_geopolitics(lowered_title)
                ):
                    return 0.0
                # All detected events are sign-zero (e.g., GENERAL_MACRO) -> treat as no usable event type
                asset_sensitivity = ASSET_SENSITIVITY_UNKNOWN
    # else: no detected events, leave asset_sensitivity as ASSET_SENSITIVITY_UNKNOWN (0.5)

    from app.analysis import text_quality as tq
    from app.analysis.release_surprise import is_api_crude_inventory

    news_only_mult = tq.directional_multiplier(s.title)
    if news_only_mult <= 0.0:
        return 0.0

    api_mult = API_INVENTORY_MULTIPLIER if (s.asset is Asset.OIL and is_api_crude_inventory(s.title)) else 1.0
    return decay * rel * per * qual * sess * corr * surprise * tier * metal_mult * earnings_mult * asset_sensitivity * s.speaker_tier * news_only_mult * api_mult


def _mode_for(signals: Sequence[WeightedSignal]) -> str:
    """
    How these signals were classified, reported truthfully (Step 3).

        every contributing signal is "llm"        -> "llm"
        every contributing signal is "heuristic"  -> "heuristic"
        a blend of the two (or any other value)   -> "mixed"
        nothing contributed at all                -> "heuristic"

    ``WeightedSignal.mode`` is populated from ``NewsArticle.analysis_mode`` by
    ``build_signal``. Before Step 3 the pipeline never passed it, so every
    signal defaulted to "heuristic" and the card claimed a rule engine even
    when the LLM had classified every headline behind it. The footer now shows
    the real mode, and a card that reads "mixed" is a genuine blend -
    typically LLM-classified news alongside rule-based calendar prints, which
    are always computed and therefore always heuristic.
    """
    modes = {s.mode for s in signals if s.mode}
    if not modes:
        return "heuristic"
    if len(modes) == 1:
        return modes.pop()
    return "mixed"


def _rumour_duplicate_ids(
    signals: Sequence[WeightedSignal],
    now: datetime | None,
    superseded: set[int],
) -> set[int]:
    """Collapse repeated copies of one unverified rumour so they count as ONE story."""
    from app.analysis.cue_rules import detect_verification

    best_by_story: dict[tuple, tuple[float, int]] = {}
    dup_ids: set[int] = set()
    for s in signals:
        if id(s) in superseded or not _passes_impact_gate(s):
            continue
        if detect_verification(s.title) is not Verification.UNVERIFIED:
            continue
        cid = (getattr(s, "cluster_id", "") or "").strip()
        ekey = (getattr(s, "event_key", "") or "").strip()
        if cid:
            story_key = (s.asset, "cluster", cid, s.direction)
        elif ekey:
            story_key = (s.asset, "event", ekey, s.direction)
        else:
            norm = " ".join(re.findall(r"[a-z0-9]+", (s.title or "").lower()))
            story_key = (s.asset, "title", norm, s.direction)
        w = _signal_weight(s, now)
        prev = best_by_story.get(story_key)
        if prev is None:
            best_by_story[story_key] = (w, id(s))
        elif w > prev[0]:
            dup_ids.add(prev[1])
            best_by_story[story_key] = (w, id(s))
        else:
            dup_ids.add(id(s))
    return dup_ids


def _conflict_duplicate_ids(
    signals: Sequence[WeightedSignal],
    now: datetime | None,
    excluded: set[int],
) -> set[int]:
    """Collapse repeated reports on the same fighting so they count ONCE."""
    from app.analysis.transmission_map import conflict_fighting_key

    best_by_conflict: dict[tuple, tuple[float, int]] = {}
    dup_ids: set[int] = set()
    for s in signals:
        if id(s) in excluded or not _passes_impact_gate(s):
            continue
        if s.direction not in (Direction.BULLISH, Direction.BEARISH):
            continue
        ckey = conflict_fighting_key(s.title, s.category)
        if ckey is None:
            continue
        story_key = (s.asset, ckey, s.direction)
        w = _signal_weight(s, now)
        prev = best_by_conflict.get(story_key)
        if prev is None:
            best_by_conflict[story_key] = (w, id(s))
        elif w > prev[0]:
            dup_ids.add(prev[1])
            best_by_conflict[story_key] = (w, id(s))
        else:
            dup_ids.add(id(s))
    return dup_ids


def _etf_flow_duplicate_ids(
    signals: Sequence[WeightedSignal],
    now: datetime | None,
    excluded: set[int],
) -> set[int]:
    """Collapse same-day, same-direction ETF-flow headlines for BTC and GOLD into one vote."""
    best_by_day: dict[tuple, tuple[float, datetime, int]] = {}
    dup_ids: set[int] = set()
    for s in signals:
        if id(s) in excluded or not _passes_impact_gate(s):
            continue
        if s.asset not in (Asset.BITCOIN, Asset.GOLD):
            continue
        if s.direction not in (Direction.BULLISH, Direction.BEARISH):
            continue
        title_low = (s.title or "").lower()
        if "mixed" in title_low:
            continue
        is_etf_flow = (
            s.category in (NewsCategory.BITCOIN_ETF_FLOWS, NewsCategory.ETF_FLOWS)
            or ("etf" in title_low and ("inflow" in title_low or "outflow" in title_low))
        )
        has_flow_figure = bool(re.search(r"\$\d|\d+\s*[mbk]\b|\b(?:million|billion|continue)\b", title_low))
        if not is_etf_flow or not has_flow_figure or s.published_at is None:
            continue
        dt = _ensure_aware(s.published_at)
        key = (s.asset, dt.date(), s.direction)
        w = _signal_weight(s, now)
        rank = (w, dt, id(s))
        prev = best_by_day.get(key)
        if prev is None:
            best_by_day[key] = rank
        elif (rank[0], rank[1]) > (prev[0], prev[1]):
            dup_ids.add(prev[2])
            best_by_day[key] = rank
        else:
            dup_ids.add(id(s))
    return dup_ids


def _aggregate(signals: Sequence[WeightedSignal],
               now: datetime | None = None) -> dict:
    """Shared weighted-sum core. Returns raw totals and per-side items."""
    bull = bear = directionless = 0.0
    bull_items: list[tuple[float, WeightedSignal]] = []
    bear_items: list[tuple[float, WeightedSignal]] = []
    used = 0
    clusters: set[str] = set()

    if now is None:
        now = _now_aware(None)

    superseded = _superseded_signal_ids(signals)
    rumour_dups = _rumour_duplicate_ids(signals, now, superseded)
    conflict_dups = _conflict_duplicate_ids(signals, now, superseded | rumour_dups)
    etf_dups = _etf_flow_duplicate_ids(signals, now, superseded | rumour_dups | conflict_dups)

    for s in signals:
        if id(s) in superseded or id(s) in rumour_dups or id(s) in conflict_dups or id(s) in etf_dups:
            s.recency = 0.0
            s.final_weight = 0.0
            s.magnitude = 0.0
            s.contribution = 0.0
            continue
        weight = _signal_weight(s, now)
        s.recency = weight
        s.final_weight = weight
        if weight <= 0:
            continue

        magnitude = weight * STRENGTH_MULT.get(s.strength, 0.45)
        s.magnitude = magnitude
        if s.direction is Direction.BULLISH:
            sign = 1.0
        elif s.direction is Direction.BEARISH:
            sign = -1.0
        else:
            sign = 0.0
        s.contribution = sign * magnitude

        if sign > 0:
            bull += magnitude
            bull_items.append((magnitude, s))
        elif sign < 0:
            bear += magnitude
            bear_items.append((magnitude, s))
        else:
            # An item that takes no side is never forced onto one. It counts
            # against conviction instead; MIXED counts double.
            directionless += magnitude * (1.4 if s.direction is Direction.MIXED
                                          else 1.0)
        if s.cluster_id:
            clusters.add(s.cluster_id)
        used += 1

    # --- News velocity burst bonus (IMPROVEMENT 1) ---
    # A cluster of same-direction headlines in the last 15 minutes is a
    # momentum cue: multiply the side's total so it can punch through a
    # marginal FLIP_MARGIN. Conflicting bursts (both sides >= 2 in the
    # window) cancel the bonus entirely - that is a tug-of-war, not a trend.
    burst_signals = [s for s in signals
                     if id(s) not in superseded
                     and id(s) not in rumour_dups
                     and id(s) not in conflict_dups
                     and _passes_impact_gate(s)
                     and s.published_at is not None
                     and (now - _ensure_aware(s.published_at)).total_seconds() <= 900]
    burst_bull = sum(1 for s in burst_signals
                     if s.direction is Direction.BULLISH)
    burst_bear = sum(1 for s in burst_signals
                     if s.direction is Direction.BEARISH)
    conflicting_burst = burst_bull >= 2 and burst_bear >= 2

    if not conflicting_burst:
        if burst_bull >= 5 and burst_bull > burst_bear:
            bull *= 1.0
        elif burst_bull >= 3 and burst_bull > burst_bear:
            bull *= 1.0
        elif burst_bear >= 5 and burst_bear > burst_bull:
            bear *= 1.0
        elif burst_bear >= 3 and burst_bear > burst_bull:
            bear *= 1.0

    return {"bull": bull, "bear": bear, "directionless": directionless,
            "bull_items": bull_items, "bear_items": bear_items,
            "used": used, "clusters": len(clusters),
            "burst_bull": burst_bull, "burst_bear": burst_bear,
            "conflicting_burst": conflicting_burst}


def _score_from(bull: float, bear: float) -> float:
    """Map the two weighted totals onto a signed -100..+100 score."""
    from app.config import (CONTRADICTION_DAMPENER_ENABLED,
                            CONTRADICTION_DAMPENER_FACTOR,
                            CONTRADICTION_RATIO)

    total = bull + bear
    if total <= 0:
        return 0.0
    score = round(100.0 * (bull - bear) / total, 1)
    # STEP 8: contradiction dampener.
    #
    # When the two sides are genuinely close, the news is fighting itself and
    # the difference is mostly which side happened to land the heavier single
    # headline. Projecting that to 67/33 published a conviction the evidence
    # did not support. Halving the score here means the split (and therefore
    # the displayed percentage) shows a lean, not a verdict.
    #
    # The 0.6 threshold is the same ratio the confidence blend uses for
    # "agreement": min/max > 0.6 is the point at which the weaker side is at
    # least 60% of the stronger, i.e. the fight is real rather than noise.
    if CONTRADICTION_DAMPENER_ENABLED:
        smaller = min(bull, bear)
        larger = max(bull, bear)
        if larger > 0 and smaller / larger > CONTRADICTION_RATIO:
            score = round(
                score * CONTRADICTION_DAMPENER_FACTOR, 1)
    return score


def _damped_score(raw_score: float, total_weight: float) -> float:
    """
    Apply dampening to the raw score based on total evidence weight.

    Formula: damped = raw * total_weight / (total_weight + k)
    
    When total_weight is 0, returns 0.
    When k=0, returns raw (no dampening).
    As total_weight increases, damped approaches raw.
    
    The raw score is preserved for bias labels, flip margin and stability-hold
    logic. The damped score is for display and cue strength only.
    """
    k = getattr(settings, "score_damping_k", 0.5)
    if total_weight <= 0:
        return 0.0
    if k <= 0:
        return raw_score
    return round(raw_score * total_weight / (total_weight + k), 1)


def _confidence_from(bull: float, bear: float, directionless: float,
                     used: int) -> float:
    """
    How much the evidence supports the reading.

    Blends conviction (how one-sided), breadth (how many distinct events),
    agreement (how much the two sides fight) and certainty (how much of the
    input was directional at all), then clamps.
    """
    directional = bull + bear
    if directional <= 0:
        return 0.0

    net = abs(bull - bear) / directional
    conviction = min(1.0, net / 0.6)
    breadth = min(1.0, used / 8.0)
    agreement = 1.0 - (2.0 * min(bull, bear) / directional)
    total_flow = directional + directionless
    certainty = directional / total_flow if total_flow > 0 else 0.0

    confidence = (0.40 * conviction + 0.28 * breadth + 0.22 * agreement) * certainty

    # STEP 10: remap onto the observed hit rates. Identity until a fit exists,
    # so this is a no-op today - see confidence_calibration for why any number
    # invented here would be an unfounded formula.
    try:
        from app.analysis.confidence_calibration import calibrate_confidence
        confidence = calibrate_confidence(confidence)
    except Exception:  # noqa: BLE001 - calibration must never break scoring
        pass

    return round(max(0.0, min(0.95, confidence)), 3)


def _directional_bias(direction: Direction | None) -> Bias | None:
    """BULLISH/BEARISH map to themselves; MIXED/NEUTRAL/None have no side."""
    if direction is Direction.BULLISH:
        return Bias.BULLISH
    if direction is Direction.BEARISH:
        return Bias.BEARISH
    return None


def _tie_break_bias(signals: Sequence[WeightedSignal],
                    history_key: str | None = None,
                    now: datetime | None = None) -> Bias:
    """Retired forced tie-break helper (kept only for legacy imports).

    Inside +/- EPS, conflicting or insufficient evidence now returns
    ``Bias.NEUTRAL`` rather than guessing a side.
    """
    return Bias.NEUTRAL


def _carry_forward_bias(signals: Sequence[WeightedSignal],
                        history_key: str) -> tuple[Bias, str]:
    """Retired carry-forward helper: empty windows now emit Bias.NEUTRAL."""
    return (Bias.NEUTRAL, "No relevant news in the window (NEUTRAL / NO SIGNAL).")


def _top_drivers(items: Sequence[tuple[float, WeightedSignal]],
                 limit: int = 3) -> list[Driver]:
    """Top N drivers, strongest first, each with its signed contribution."""
    out = [Driver(title=s.title, contribution=round(magnitude, 4),
                  direction=s.direction.value, weight=round(s.final_weight, 4),
                  market_label=getattr(s, "market_label", ""))
           for magnitude, s in items]
    out.sort(key=lambda d: abs(d.contribution), reverse=True)
    return out[:limit]


def _strongest_conflict(bull_items: Sequence[tuple[float, WeightedSignal]],
                        bear_items: Sequence[tuple[float, WeightedSignal]]) -> Driver | None:
    """The single opposing headline the trader most needs to know about."""
    if not bull_items or not bear_items:
        return None
    # Whichever side is currently losing, name its biggest driver. Compare on
    # magnitude only - a tie must fall back to the signal, never to the tuple
    # comparison, which would try to order the dataclasses themselves.
    if bull_items[0][0] <= bear_items[0][0]:
        candidates = bull_items
    else:
        candidates = bear_items
    magnitude, s = max(candidates, key=lambda x: x[0])
    return Driver(title=s.title, contribution=round(-magnitude, 4),
                  direction=s.direction.value, weight=round(s.final_weight, 4),
                  market_label=getattr(s, "market_label", ""))


def _delta_60m(signals: Sequence[WeightedSignal], asset: Asset,
               now: datetime | None) -> float:
    """
    How much the score MOVED because of the last hour of news (item 10).

    The score an hour ago is the reading computed from every signal EXCEPT the
    ones published inside the recent window. The delta is the difference, so a
    trader can see at a glance whether the current bias was just made or has
    been standing all session.
    """
    from app.config import settings

    if now is None:
        return 0.0
    cutoff = now - timedelta(minutes=int(settings.delta_window_minutes))
    older = [s for s in signals
             if s.asset is asset and not (s.published_at is not None
                                         and _ensure_aware(s.published_at) >= cutoff)]

    prior = _aggregate(older, now)
    prior_score = _score_from(prior["bull"], prior["bear"])
    current = _aggregate([s for s in signals if s.asset is asset], now)
    current_score = _score_from(current["bull"], current["bear"])
    if prior["used"] == 0:
        # Nothing outside the window means there is no earlier reading at all:
        # the whole current score was made in the last hour.
        return current_score
    return round(current_score - prior_score, 1)


def compute(signals: Sequence[WeightedSignal], asset: Asset,
            now: datetime | None = None,
            session: SessionName | None = None,
            timeframe: str = "day",
            event_risk: bool = False,
            event_risk_note: str = "",
            history_key: str | None = None) -> SentimentResult:
    """Aggregate weighted signals into the three-state asset verdict.

    - Case 1 (empty / irrelevant): no relevant signals -> ``Bias.NEUTRAL``,
      ``score=0.0``, ``signal_count=0``.
    - Case 2 (relevant but neutral / sub-floor): zero directional weight or
      ``total_weight < MIN_TOTAL_WEIGHT`` -> ``Bias.NEUTRAL``, ``score=0.0``,
      ``signal_count > 0``.
    - Case 3 (conflicting evidence): opposing directional sides offset inside
      ``+/- EPS`` -> ``Bias.NEUTRAL``, ``score=0.0``, ``conflict`` and
      both ``bull_drivers`` / ``bear_drivers`` preserved.
    - Otherwise ``BULLISH`` (``raw >= +EPS``) or ``BEARISH`` (``raw <= -EPS``).
    """
    _maybe_reset_bias_history()
    # P2/P3: session-scoped + timeframe-scoped bias key.
    # Bias is tracked per (asset, session, timeframe) so a day trader can
    # see Asia vs Europe vs US bias separately, and intraday vs session vs day.
    # When session is None (no session passed), fall back to the plain
    # asset-value key for backward compatibility with existing callers.
    if history_key is not None:
        key = history_key
    elif session is not None:
        key = f"{asset.value}:{session.value}:{timeframe}"
    else:
        key = asset.value
    relevant = [s for s in signals if s.asset is asset]
    mode = _mode_for(relevant)

    from app.utils import timeutils as T
    label_now = T.market_status_label(asset, now)

    if not relevant:
        return SentimentResult(
            asset=asset, score=0.0, raw_score=0.0, confidence=0.0,
            bias=Bias.NEUTRAL, mode=mode,
            contributing_articles=0, contributing_clusters=0,
            event_risk=event_risk, event_risk_note=event_risk_note,
            stale=False, signal_count=0,
            burst_bull=0, burst_bear=0,
            note="No relevant news in the window (NEUTRAL / NO SIGNAL).",
            damped_score=0.0,
            confidence_label="LOW",
            session=session,
            timeframe=timeframe,
            market_label=label_now,
        )

    agg = _aggregate(relevant, now)
    bull, bear = agg["bull"], agg["bear"]
    bull_items, bear_items = agg["bull_items"], agg["bear_items"]

    score = _score_from(bull, bear)
    confidence = _confidence_from(bull, bear, agg["directionless"], agg["used"])

    # --- High contradiction holds bias stronger (IMPROVEMENT 2) ---
    # When both sides are heavily weighted the news is genuinely torn, so a
    # flip should be harder: the score must cross by an extra 10 points.
    contradiction_detected = (bull > 80.0 and bear > 80.0)
    effective_flip_margin = FLIP_MARGIN + (10 if contradiction_detected else 0)

    # STEP 9.3: a cluster may already carry a recorded contradiction - two
    # readings of the SAME event key that pointed opposite ways and were
    # collapsed to one vote. That is evidence the direction was uncertain, so
    # it counts towards the flag exactly as if the engine had spotted the
    # imbalance itself, and it caps confidence and forces the LOW label below.
    if any(getattr(s, "contradiction_detected", False) for s in relevant):
        contradiction_detected = True

    # STEP 8: a detected contradiction must not be reported as a call.
    #
    # Both sides are heavily weighted, so whatever number the engine prints the
    # split is a coin toss with a thumb on the scale. Cap the confidence at
    # TIEBREAK_MAX_CONFIDENCE (0.30) and force the LOW label, so a card cannot
    # show "BEARISH 67%" alongside confidence 0.62 and be read as conviction.
    # The flip-margin widening above already handles the "should we flip" half;
    # this handles the "how loudly do we speak" half.
    if contradiction_detected:
        confidence = min(confidence, TIEBREAK_MAX_CONFIDENCE)

    # Total directional weight for dampening
    total_weight = bull + bear

    # Weight / directionless gate: relevant items with zero directional weight,
    # total directional weight below MIN_TOTAL_WEIGHT, or a single lone rumour/commentary
    # withhold a directional call as NEUTRAL instead of forcing a weak binary lean.
    from app.analysis.cue_rules import detect_verification
    from app.analysis.text_quality import is_disputed_event

    directional_sigs = [sig for _, sig in bull_items] + [sig for _, sig in bear_items]
    is_lone_tier3 = (
        len(directional_sigs) == 1
        and not is_disputed_event(directional_sigs[0].title)
        and (
            event_tier(directional_sigs[0]) == "TIER_3"
            or detect_verification(directional_sigs[0].title) is Verification.UNVERIFIED
        )
    )
    is_lone_tier4 = (
        bool(directional_sigs)
        and all((s.source_quality or "").upper() == "TIER_4_OTHER" for s in directional_sigs)
        and len({(s.cluster_id or s.event_key or s.title) for s in directional_sigs}) == 1
    )
    if total_weight < MIN_TOTAL_WEIGHT or is_lone_tier3 or is_lone_tier4:
        conflict_early = _strongest_conflict(bull_items, bear_items)
        bull_drivers_early = _top_drivers(bull_items)
        bear_drivers_early = _top_drivers(bear_items)
        if total_weight == 0.0:
            neutral_note = "Relevant news has no directional signal (NEUTRAL / NO SIGNAL)."
        elif is_lone_tier4:
            neutral_note = (
                "Single TIER_4_OTHER event cannot set direction alone (NEUTRAL / NO SIGNAL)."
            )
        elif is_lone_tier3:
            neutral_note = (
                "Lone rumour or commentary cannot set direction alone (NEUTRAL / NO SIGNAL)."
            )
        else:
            neutral_note = (
                f"Evidence below minimum weight floor ({MIN_TOTAL_WEIGHT:.2f}); "
                "withholding signal (NEUTRAL)."
            )
        weak_raw = _score_from(bull, bear) if total_weight > 0.0 else 0.0
        return SentimentResult(
            asset=asset, score=0.0, raw_score=weak_raw,
            bull_weight=bull, bear_weight=bear,
            damped_score=0.0, confidence=0.0,
            bias=Bias.NEUTRAL, mode=mode,
            drivers=bull_drivers_early + bear_drivers_early, conflict=conflict_early,
            bull_drivers=bull_drivers_early, bear_drivers=bear_drivers_early,
            delta_60m=_delta_60m(list(signals), asset, now),
            event_risk=event_risk, event_risk_note=event_risk_note,
            contributing_articles=agg["used"], contributing_clusters=agg["clusters"],
            stale=False, signal_count=len(relevant),
            burst_bull=agg["burst_bull"], burst_bear=agg["burst_bear"],
            note=neutral_note,
            contradiction_detected=contradiction_detected,
            confidence_label="LOW",
            session=session,
            timeframe=timeframe,
            market_label=label_now,
        )

    # Three-state classification: clear directional margin (|raw| >= EPS)
    # emits BULLISH/BEARISH; balanced or conflicting evidence inside +/- EPS
    # emits NEUTRAL with score=0.0 (never forced via tie-break).
    raw = score
    damped = _damped_score(raw, total_weight)
    note = ""
    if abs(damped) >= EPS:
        computed_bias = Bias.BULLISH if damped > 0 else Bias.BEARISH
    else:
        computed_bias = Bias.NEUTRAL
        damped = 0.0
        confidence = min(confidence, TIEBREAK_MAX_CONFIDENCE)
        note = (
            f"Conflicting or thin directional evidence (|damped_score| < {EPS:.1f}); "
            "withholding signal (NEUTRAL)."
        )

    leading = (
        bull_items if computed_bias is Bias.BULLISH
        else bear_items if computed_bias is Bias.BEARISH
        else []
    )
    drivers = _top_drivers(leading)
    conflict = _strongest_conflict(bull_items, bear_items)
    bull_drivers = _top_drivers(bull_items)
    bear_drivers = _top_drivers(bear_items)

    final_bias = computed_bias
    score = payload_score(raw, final_bias)
    if final_bias in (Bias.BULLISH, Bias.BEARISH):
        remember_bias(key, final_bias)
    low_quality = (final_bias is Bias.NEUTRAL) or contradiction_detected

    return SentimentResult(
        asset=asset,
        score=score,
        raw_score=raw,
        bull_weight=bull,
        bear_weight=bear,
        damped_score=damped,
        confidence=confidence,
        bias=final_bias,
        mode=mode,
        drivers=drivers,
        conflict=conflict,
        bull_drivers=bull_drivers,
        bear_drivers=bear_drivers,
        delta_60m=_delta_60m(list(signals), asset, now),
        event_risk=event_risk,
        event_risk_note=event_risk_note,
        contributing_articles=agg["used"],
        contributing_clusters=agg["clusters"],
        stale=False,
        signal_count=len(relevant),
        burst_bull=agg["burst_bull"],
        burst_bear=agg["burst_bear"],
        note=note,
        contradiction_detected=contradiction_detected,
        confidence_label=confidence_label_for(confidence, low_quality),
        session=session,
        timeframe=timeframe,
        market_label=label_now,
    )


def compute_timeframes(signals: Sequence[WeightedSignal], asset: Asset,
                       now: datetime | None = None,
                       session: SessionName | None = None,
                       event_risk: bool = False,
                       event_risk_note: str = "") -> dict[str, SentimentResult]:
    """
    P3: Multi-timeframe bias computation.

    Computes bias for three timeframes on the same asset:
      - "intraday": signals published within the last delta_window_minutes
      - "session":  signals published since the current session opened
      - "day":      all signals in today's window

    Returns a dict keyed by timeframe name, each a SentimentResult with the
    corresponding timeframe and session set. Used by the dashboard to show
    intraday/session/day bias side by side.
    """
    from app.config import settings
    from app.utils.timestamp_parse import age_hours

    if now is None:
        now = _now_aware(None)

    # --- Intraday: last delta_window_minutes ---
    delta_cutoff = now - timedelta(
        minutes=int(settings.delta_window_minutes))
    intraday_signals = [
        s for s in signals
        if s.published_at is not None
        and _ensure_aware(s.published_at) >= delta_cutoff
    ]

    # --- Session: since session open ---
    session_signals = list(signals)  # fallback to all if session detection fails
    try:
        from app.market.session_detector import detect_session, _session_start
        sess = session or detect_session(now)
        sess_start = _session_start(now, sess)
        session_signals = [
            s for s in signals
            if s.published_at is not None
            and _ensure_aware(s.published_at) >= sess_start
        ]
    except Exception:  # noqa: BLE001 - fall back to all signals
        pass

    results: dict[str, SentimentResult] = {}
    for tf_name, tf_signals in (("intraday", intraday_signals),
                                 ("session", session_signals),
                                 ("day", list(signals))):
        results[tf_name] = compute(
            tf_signals, asset, now=now,
            session=session, timeframe=tf_name,
            event_risk=event_risk, event_risk_note=event_risk_note)

    return results


def score_from_signals(signals: Sequence[WeightedSignal], asset: Asset,
                       now: datetime | None = None) -> float:
    """Convenience wrapper returning only the signed score."""
    return compute(signals, asset, now=now).score