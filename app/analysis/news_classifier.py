"""
NEWS CLASSIFIER (section 26 - NLP / LLM ANALYSIS).

Classifies each article into: category, economic importance, report kind,
verification status, and a per-asset direction / strength / relevance /
persistence with an explicit transmission chain.

Two engines:
  * LLM engine - used when LLM_API_KEY is configured. Works with any
    OpenAI-compatible endpoint (NVIDIA NIM, DeepSeek, OpenRouter, Groq...).
  * Heuristic engine - deterministic rules, always available.

The active mode is recorded on every result so the dashboard can never
present heuristic output as if it were model-derived.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from app.analysis import llm_client
from app.analysis.asset_relevance import relevance_for, relevant_assets
from app.analysis.cue_rules import (
    TRANSMISSION,
    detect_category,
    detect_importance,
    detect_metal_character,
    detect_report_kind,
    detect_verification,
    detect_speaker_tier,
)
from app.config import settings
from app.logging_conf import get_logger
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
    Verification,
)

log = get_logger(__name__)

MAX_BODY_CHARS = 2000

# Per-article LLM wall-clock budget. Reasoning models can need well over 40s
# under load; 60s keeps a single slow article from stalling while the circuit
# breaker still protects against a dead endpoint.
LLM_PER_ARTICLE_TIMEOUT = 60

# Max concurrent LLM calls per tick. Keeps the event loop responsive and
# respects provider rate limits.
LLM_MAX_CONCURRENT = settings.llm_max_concurrent

_LLM_SEMAPHORE: asyncio.Semaphore | None = None


def _llm_semaphore() -> asyncio.Semaphore:
    """Lazily created concurrency limiter for LLM classify calls."""
    global _LLM_SEMAPHORE
    if _LLM_SEMAPHORE is None:
        _LLM_SEMAPHORE = asyncio.Semaphore(LLM_MAX_CONCURRENT)
    return _LLM_SEMAPHORE


@dataclass
class AssetAnalysis:
    asset: Asset
    direction: Direction = Direction.NEUTRAL
    strength: ImpactStrength = ImpactStrength.LOW
    relevance: float = 0.0
    persistence: float = 0.5
    reason: str = ""
    transmission: str = ""
    metal_character: str | None = None
    speaker_tier: float = 1.0
    market_label: str = ""


def _apply_market_status_labels(result: ArticleAnalysis,
                                published_at=None) -> None:
    """Attach the informational 'market closed' label without altering scores."""
    if published_at is None or not result.assets:
        return
    from app.utils import timeutils as T
    for impact in result.assets:
        impact.market_label = T.market_status_label(impact.asset, published_at)


def _apply_equity_rules(result: ArticleAnalysis, text: str) -> None:
    """Enforce Equities (US/EU/Asia) transmission rules on BOTH keyword & LLM paths."""
    from app.analysis.transmission_map import EventType, detect_event_types, transmission

    if not result.assets:
        return
    detected = detect_event_types(text, result.category)
    if EventType.RECESSION_CUT in detected and EventType.DOVISH_POLICY in detected:
        detected = [e for e in detected if e is not EventType.DOVISH_POLICY]

    eq_events = [e for e in detected if e is not EventType.GENERAL_MACRO]
    nonzero_eq = [e for e in eq_events if transmission(e, Asset.EQUITY).sign != 0]

    for impact in result.assets:
        if impact.asset is not Asset.EQUITY:
            continue
        if EventType.RECESSION_CUT in eq_events:
            impact.direction = Direction.BEARISH
            impact.transmission = _transmission_for(Asset.EQUITY, Direction.BEARISH)
            impact.reason = "Recession-driven rate cut -> BEARISH for EQUITY."
        elif eq_events and not nonzero_eq:
            jobs_only = any(e in (EventType.STRONG_JOBS, EventType.WEAK_JOBS) for e in eq_events)
            usd_or_glut = any(
                e in (EventType.STRONG_USD, EventType.WEAK_USD, EventType.OIL_SUPPLY_GLUT)
                for e in eq_events
            )
            if jobs_only and impact.direction is not Direction.MIXED:
                impact.direction = Direction.MIXED
                impact.strength = ImpactStrength.MEDIUM
                impact.transmission = _transmission_for(Asset.EQUITY, Direction.MIXED)
                impact.reason = "Strong or weak jobs data alone -> MIXED for EQUITY."
            elif usd_or_glut and not jobs_only and impact.direction is not Direction.NEUTRAL:
                impact.direction = Direction.NEUTRAL
                impact.strength = ImpactStrength.LOW
                impact.transmission = _transmission_for(Asset.EQUITY, Direction.NEUTRAL)
                impact.reason = "USD move or oil supply glut -> NEUTRAL for EQUITY."


@dataclass
class ArticleAnalysis:
    category: NewsCategory = NewsCategory.OTHER
    importance: EconomicImportance = EconomicImportance.LOW
    report_kind: ReportKind = ReportKind.GENERAL
    verification: Verification = Verification.CONFIRMED
    event_title: str = ""
    event_summary: str = ""
    relevance_score: float = 0.0
    mode: str = "heuristic"
    note: str = ""
    assets: list[AssetAnalysis] = field(default_factory=list)


# ==========================================================================
# ONE-SHOT POLICY: may this verdict stay in the Section B feed?
# ==========================================================================
# The two impact bands that earn storage. Everything below them is noise: it
# can never reach a card (sentiment_engine._passes_impact_gate drops it), so
# under the one-shot policy it is deleted at ingest instead of stored.
HIGH_IMPORTANCE = (EconomicImportance.HIGH, EconomicImportance.VERY_HIGH)
HIGH_STRENGTH = (ImpactStrength.HIGH, ImpactStrength.VERY_HIGH)


def is_section_b_verdict(analysis: ArticleAnalysis, *,
                         llm_used: bool = True) -> bool:
    """
    True when a classified article may stay in the Section B news feed.

    KEEP when EITHER the article-level ``importance`` OR any per-asset
    ``strength`` is HIGH/VERY_HIGH. Both fields are read because the classifier
    answers with both and they can legitimately disagree:

    * ``importance`` MEDIUM/LOW with one HIGH-conviction asset is a REAL
      driver - keeping it is the only way that headline can drive a card.
    * ``importance`` HIGH with every asset LOW is a headline the model rates
      highly but which moves nothing in this engine's universe; storing it
      would be storage for nothing.

    Three switches can widen the rule back: ``drop_low_impact_articles`` off
    keeps everything, and ``only_llm_verdict_may_drop`` keeps any row the model
    did not actually judge (heuristic fallback), because such a row can never
    reach a card anyway and deleting it would only empty the feed on a day the
    model is unavailable.
    """
    from app.analysis.release_surprise import is_valid_crude_inventory_release
    from app.config import settings

    if not settings.drop_low_impact_articles:
        return True
    if settings.only_llm_verdict_may_drop and not llm_used:
        return True
    if is_valid_crude_inventory_release(getattr(analysis, "event_title", "") or ""):
        return True
    if analysis.importance in HIGH_IMPORTANCE:
        return True
    return any(a.strength in HIGH_STRENGTH
               for a in (getattr(analysis, "assets", None) or []))


# ==========================================================================
# Heuristic engine (always available)
# ==========================================================================
def _strength_from(cue_magnitude: float, relevance: float,
                   importance: EconomicImportance) -> ImpactStrength:
    """
    Map the ONE cue magnitude + relevance + importance onto a strength band.

    Item 6: ``cue_magnitude`` is the single measured cue score. Persistence is
    no longer derived from the same number (see ``_persistence_from``), so the
    same evidence is not counted three times under three names.
    """
    if cue_magnitude >= 0.80 or importance is EconomicImportance.VERY_HIGH:
        base = ImpactStrength.VERY_HIGH
    elif cue_magnitude >= 0.55:
        base = ImpactStrength.HIGH
    elif cue_magnitude >= 0.33:
        base = ImpactStrength.MEDIUM
    else:
        base = ImpactStrength.LOW
    # Weak relevance caps the strength regardless of headline drama.
    if relevance < 0.22:
        return ImpactStrength.LOW
    if relevance < 0.30 and base is ImpactStrength.VERY_HIGH:
        return ImpactStrength.HIGH
    return base


def _persistence_from(category: NewsCategory) -> float:
    """
    How long this kind of event should keep influencing today's session.

    Derived from the EVENT TYPE (the category), not from the cue total. This is
    the item 6 fix: persistence used to be a function of the same cue magnitude
    as strength and importance, so one measurement drove three multipliers.
    """
    from app.analysis.transmission_map import CATEGORY_PERSISTENCE

    return CATEGORY_PERSISTENCE.get(category, 0.5)


def _build_reason(asset: Asset, category: NewsCategory, direction: Direction,
                  text: str, dominant: str | None = None,
                  priced_in: bool = False) -> str:
    cat_label = category.value if category else "news"
    snippet = " ".join(text.split())[:110]
    parts = [
        f"{cat_label} headline reading net {direction.value.lower()} for "
        f"{asset.label} ({asset.value})."
    ]
    if dominant:
        parts.append(f"Transmission path: {dominant}.")
    if priced_in:
        parts.append("Price-action report only - directional weight suppressed.")
    parts.append(f'Snippet: "{snippet}"')
    return " ".join(parts)


def _transmission_for(asset: Asset, direction: Direction) -> str:
    if direction in (Direction.BULLISH, Direction.BEARISH):
        return TRANSMISSION[direction.value].get(asset, "Transmission unclear.")
    return ("No dominant directional transmission path; treated as a neutral "
            "intraday input for this asset.")


def _apply_release_surprise(result: ArticleAnalysis, text: str) -> None:
    """
    TASK 3: an article reporting an ACTUAL scheduled-data print takes each
    asset's direction from the SURPRISE (actual minus forecast, falling back
    to previous) via the per-asset table - never from words like "rises" or
    "falls". The existing cue direction is kept only when forecast and
    previous are both missing, i.e. there is nothing to compare against.

    TASK 3d: multiple prints in one headline are combined by weight.
    """
    from app.analysis.release_surprise import (
        combine_prints_for_asset,
        parse_all,
    )

    prints = parse_all(text)
    if not prints:
        return
    result.report_kind = ReportKind.ACTUAL

    for impact in result.assets:
        # Combine all prints for this asset
        direction, combined_weight = combine_prints_for_asset(
            impact.asset, prints, impact.direction, use_equity_column=False, text=text)
        impact.direction = direction
        # Update surprise_weight on the signal (will be used downstream)
        # Note: the signal's surprise_weight is set at ingest time in pipeline.py
        # from the single print. Here we just update the direction.
        # The weight is already applied via the signal's surprise_weight field.

        # Determine base for reason string (use the first print with an expectation)
        base = None
        label = ""
        for p in prints:
            if p.forecast is not None:
                base = p.forecast
                label = "forecast"
                break
            elif p.previous is not None:
                base = p.previous
                label = "previous"
                break

        if base is None:
            impact.reason = (
                f"Actual {prints[0].actual:g} with no published expectation - "
                f"cue direction kept ({direction.value.lower()}) for "
                f"{impact.asset.label}.")
        else:
            impact.reason = (
                f"Actual {prints[0].actual:g} vs {base:g} {label} "
                f"({prints[0].actual - base:+g}) -> {direction.value.lower()} "
                f"for {impact.asset.label}.")
        impact.transmission = _transmission_for(impact.asset, direction)


def _apply_crude_inventory_rules(result: ArticleAnalysis, text: str) -> None:
    """Enforce EIA/API crude inventory and refined-product rules on BOTH paths."""
    from app.analysis import text_quality as tq
    from app.analysis.release_surprise import (
        is_api_crude_inventory,
        is_refined_product_only_stocks,
        resolve_crude_inventory,
    )

    if is_refined_product_only_stocks(text):
        for impact in result.assets:
            if impact.asset is Asset.OIL:
                impact.direction = Direction.NEUTRAL
                impact.strength = ImpactStrength.LOW
                impact.transmission = _transmission_for(Asset.OIL, Direction.NEUTRAL)
                impact.reason = (
                    "Refined-product (gasoline/distillate) stocks are not read as "
                    "crude stocks -> NEUTRAL for USOIL."
                )
        return

    if tq.is_denied_report(text) or tq.is_pure_retraction(text):
        return

    is_rel, crude_dir, crude_reason, _, printed = resolve_crude_inventory(text)
    if not is_rel:
        return

    unnumbered_dir = False
    if crude_dir is Direction.NEUTRAL and printed is None:
        import re as _re
        _low = (text or "").lower()
        _is_inline = bool(_re.search(r"\b(?:in line|as expected|unchanged|matches forecast|meets forecast)\b", _low))
        _has_draw = bool(_re.search(r"\b(?:draw|drawdown|drop|drops|dropped|fell|fall|falls|decline|declines|declined)\b", _low))
        _has_build = bool(_re.search(r"\b(?:build|builds|built|rise|rises|rose|increase|increases|increased|surge|surges|surged)\b", _low))
        if not _is_inline and _has_draw and not _has_build:
            crude_dir = Direction.BULLISH
            crude_reason = "Unnumbered crude inventory draw/drop -> BULLISH for Oil (USOIL)."
            unnumbered_dir = True
        elif _has_build and not _has_draw:
            crude_dir = Direction.BEARISH
            crude_reason = "Unnumbered crude inventory build/rise -> BEARISH for Oil (USOIL)."
            unnumbered_dir = True

    result.report_kind = ReportKind.ACTUAL
    if result.importance in (EconomicImportance.LOW, EconomicImportance.MEDIUM):
        result.importance = EconomicImportance.HIGH

    is_api = is_api_crude_inventory(text)
    if unnumbered_dir:
        target_strength = ImpactStrength.MEDIUM
    elif crude_dir in (Direction.BULLISH, Direction.BEARISH):
        large_surprise = bool(
            printed is not None
            and printed.forecast is not None
            and abs(float(printed.actual) - float(printed.forecast)) >= 1_500_000.0
        )
        if not is_api and (large_surprise or result.importance is EconomicImportance.VERY_HIGH):
            target_strength = ImpactStrength.VERY_HIGH
        else:
            target_strength = ImpactStrength.HIGH
    else:
        target_strength = ImpactStrength.LOW

    oil_impact = next((a for a in result.assets if a.asset is Asset.OIL), None)
    if oil_impact is None:
        rel = max(0.95, relevance_for(result.category, Asset.OIL, text))
        result.assets.append(
            AssetAnalysis(
                asset=Asset.OIL,
                direction=crude_dir,
                strength=target_strength,
                relevance=rel,
                persistence=_persistence_from(result.category),
                reason=crude_reason,
                transmission=_transmission_for(Asset.OIL, crude_dir),
            )
        )
    else:
        oil_impact.direction = crude_dir
        oil_impact.strength = target_strength
        oil_impact.reason = crude_reason
        oil_impact.transmission = _transmission_for(Asset.OIL, crude_dir)
    result.relevance_score = max(
        result.relevance_score,
        max((a.relevance for a in result.assets), default=0.0),
    )


def _apply_geopolitical_guards(result: ArticleAnalysis, text: str) -> None:
    """Enforce deterministic geopolitical filters on BOTH keyword and LLM paths.

    1. Routine battlefield updates with no new escalation or market link -> NEUTRAL.
    2. Oil geopolitics counts only if production, infrastructure, or shipping is threatened.
    3. Gold and Silver react only to major new escalation (not routine combat/skirmishes).
    """
    from app.analysis.transmission_map import (
        EventType,
        allows_precious_metal_geopolitics,
        detect_event_types,
        has_oil_geopolitical_link,
        is_routine_battlefield_update,
        transmission,
    )

    if not result.assets:
        return

    lowered = (text or "").lower()
    detected = detect_event_types(text, result.category)
    non_geo_directional = {
        et for et in detected
        if et not in (
            EventType.GENERAL_MACRO,
            EventType.GEOPOLITICAL_RISK,
            EventType.GEOPOLITICAL_DEESCALATION,
        )
    }

    if is_routine_battlefield_update(text) and not non_geo_directional:
        for impact in result.assets:
            if impact.direction is not Direction.NEUTRAL:
                impact.direction = Direction.NEUTRAL
                impact.strength = ImpactStrength.LOW
                impact.transmission = _transmission_for(impact.asset, Direction.NEUTRAL)
                impact.reason = (
                    "Routine battlefield update with no new escalation or market link "
                    f"-> NEUTRAL for {impact.asset.value}."
                )
        return

    is_geo_context = (
        result.category is NewsCategory.GEOPOLITICS
        or EventType.GEOPOLITICAL_RISK in detected
        or EventType.GEOPOLITICAL_DEESCALATION in detected
    )
    if not is_geo_context:
        return

    for impact in result.assets:
        if impact.direction not in (Direction.BULLISH, Direction.BEARISH):
            continue
        asset_non_geo = any(
            transmission(et, impact.asset).sign != 0
            for et in non_geo_directional
        )
        if asset_non_geo:
            continue
        if impact.asset is Asset.OIL and not has_oil_geopolitical_link(lowered):
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            impact.transmission = _transmission_for(impact.asset, Direction.NEUTRAL)
            impact.reason = (
                "Geopolitical story without oil production, infrastructure, or shipping threat "
                "-> NEUTRAL for USOIL."
            )
        elif (
            impact.asset in (Asset.GOLD, Asset.SILVER)
            and EventType.GEOPOLITICAL_DEESCALATION not in detected
            and not allows_precious_metal_geopolitics(text)
        ):
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            impact.transmission = _transmission_for(impact.asset, Direction.NEUTRAL)
            impact.reason = (
                "Non-major conflict update without major new escalation "
                f"-> NEUTRAL for {impact.asset.value}."
            )


def _apply_negation_and_denial_guards(result: ArticleAnalysis, text: str) -> None:
    """Enforce deterministic rumour-verification, denied-report, and reversed-expectation guards."""
    from app.analysis import text_quality as tq
    from app.analysis.transmission_map import resolve as resolve_tm

    if detect_verification(text) is Verification.UNVERIFIED:
        result.verification = Verification.UNVERIFIED

    if tq.is_pure_retraction(text):
        result.verification = Verification.UNVERIFIED
        for impact in result.assets:
            if impact.direction is not Direction.NEUTRAL:
                impact.direction = Direction.NEUTRAL
                impact.strength = ImpactStrength.LOW
                impact.transmission = _transmission_for(impact.asset, Direction.NEUTRAL)
                impact.reason = f"Retracted report -> NEUTRAL for {impact.asset.value}."
        return

    if tq.is_disputed_event(text):
        result.verification = Verification.UNVERIFIED
        has_dir = any(
            impact.direction in (Direction.BULLISH, Direction.BEARISH)
            for impact in result.assets
        )
        if not has_dir:
            resolved = resolve_tm(text, result.category)
            by_asset = {a.asset: a for a in result.assets}
            for asset in relevant_assets(result.category, text):
                imp_tm = resolved.get(asset)
                if imp_tm is None or imp_tm.direction not in (Direction.BULLISH, Direction.BEARISH):
                    continue
                if asset in by_asset:
                    target = by_asset[asset]
                    target.direction = imp_tm.direction
                    target.strength = ImpactStrength.HIGH if target.strength is ImpactStrength.LOW else target.strength
                    target.transmission = _transmission_for(asset, imp_tm.direction)
                    target.reason = f"Disputed attack/disruption claim -> low-weight {imp_tm.direction.value} for {asset.value}."
                else:
                    result.assets.append(
                        AssetAnalysis(
                            asset=asset,
                            direction=imp_tm.direction,
                            strength=ImpactStrength.HIGH,
                            relevance=relevance_for(result.category, asset, text),
                            persistence=_persistence_from(result.category),
                            reason=f"Disputed attack/disruption claim -> low-weight {imp_tm.direction.value} for {asset.value}.",
                            transmission=_transmission_for(asset, imp_tm.direction),
                        )
                    )
        return

    if tq.is_denied_report(text):
        result.verification = Verification.UNVERIFIED
        for impact in result.assets:
            if impact.direction is not Direction.NEUTRAL:
                impact.direction = Direction.NEUTRAL
                impact.strength = ImpactStrength.LOW
                impact.transmission = _transmission_for(impact.asset, Direction.NEUTRAL)
                impact.reason = f"Denied rumour or report -> NEUTRAL for {impact.asset.value}."
        return

    _, reversed_names = tq.detect_reversed_expectations(text)
    if not reversed_names or not result.assets:
        return
    resolved = resolve_tm(text, result.category)
    for impact in result.assets:
        expected = resolved.get(impact.asset)
        if expected is None or expected.direction is Direction.NEUTRAL:
            continue
        if (
            impact.direction in (Direction.BULLISH, Direction.BEARISH)
            and impact.direction is not expected.direction
        ):
            impact.direction = expected.direction
            impact.transmission = _transmission_for(impact.asset, expected.direction)
            impact.reason = (
                f"Reversed expectation -> {expected.direction.value} for {impact.asset.value}."
            )


def heuristic_analyze(title: str, body: str = "",
                      published_at=None) -> ArticleAnalysis:
    """
    Deterministic classification - the always-available fallback engine.

    Direction is now resolved PER ASSET through the transmission map rather than
    computed once and stamped onto every routed asset, so a headline that is
    bullish gold and bearish bitcoin produces exactly that.
    """
    from app.analysis import text_quality as tq
    from app.analysis.transmission_map import measure_cue_magnitude, resolve

    text = f"{title} {body}".strip()
    result = ArticleAnalysis(mode="heuristic")

    result.category = detect_category(text)
    result.importance = detect_importance(text, result.category)
    result.report_kind = detect_report_kind(text)
    result.verification = detect_verification(text)
    result.event_title = title.strip()
    result.event_summary = (body or title)[:300].strip()

    lowered = text.lower()
    # THE single cue magnitude for this article (item 6).
    cue_magnitude = measure_cue_magnitude(text)
    resolved = resolve(text, result.category, cue_magnitude)
    persistence = _persistence_from(result.category)
    quality = tq.analyse(text)

    # Step 2: pure price recaps, ratios, VIX, technical charts, or options
    # positioning with NO fundamental news cause must produce zero assets/weight.
    from app.analysis.transmission_map import EventType, detect_event_types
    _has_news_event = any(
        e is not EventType.GENERAL_MACRO
        for e in detect_event_types(text, result.category)
    )
    # Heuristic noise filter: ETF NAV notices, non-USD FX pairs, currency strength charts.
    import re as _re
    _no_asset_noise = bool(
        _re.search(r"\b(?:net asset value|nav notice|etf nav|daily nav)\b", lowered)
        or _re.search(r"\b(?:currency strength|fx strength)\b", lowered)
        or _re.search(r"\b(?:mining\b.*\b(?:acquires?|acquisition|private placement)|acquires?\b.*\bgold mine|private placement)\b", lowered)
        or _re.search(r"\b(?:eur|gbp|jpy|chf|aud|nzd|cad|sek|nok|sgd|hkd|cny|inr|mxn|brl|zar|try)/(?:eur|gbp|jpy|chf|aud|nzd|cad|sek|nok|sgd|hkd|cny|inr|mxn|brl|zar|try)\b", lowered)
    )
    if not _no_asset_noise and not tq.is_pure_price_derived(text, has_news_event=_has_news_event):
        char = detect_metal_character(lowered)
        speaker_tier = detect_speaker_tier(lowered)
        for asset in relevant_assets(result.category, text):
            rel = relevance_for(result.category, asset, text)
            impact = resolved[asset]
            result.assets.append(
                AssetAnalysis(
                    asset=asset,
                    direction=impact.direction,
                    strength=_strength_from(cue_magnitude, rel, result.importance),
                    relevance=rel,
                    persistence=persistence,
                    reason=_build_reason(asset, result.category, impact.direction,
                                         text,
                                         dominant=impact.dominant.value
                                         if impact.dominant else None,
                                         priced_in=False),
                    transmission=_transmission_for(asset, impact.direction),
                    metal_character=char if asset is Asset.SILVER else None,
                    speaker_tier=speaker_tier,
                )
            )

    # Task 3: actual-data prints decide direction from the surprise, not the
    # wording (report_kind becomes ACTUAL only when a print was parsed).
    _apply_release_surprise(result, text)
    _apply_crude_inventory_rules(result, text)
    _apply_geopolitical_guards(result, text)
    _apply_equity_rules(result, text)
    _apply_negation_and_denial_guards(result, text)

    # Opinion / outlook / "why is" / price-analysis cap: max LOW, no direction.
    _title_low = (title or "").lower()
    if result.report_kind is not ReportKind.ACTUAL and _re.search(
        r"\b(?:price analysis|market analysis|technical analysis|why is (?!the fed\b|fed\b|powell\b|inflation\b|gold\b|silver\b|oil\b|crude\b|bitcoin\b|btc\b)|outlook|opinion|commentary)\b",
        _title_low,
    ):
        for impact in result.assets:
            impact.strength = ImpactStrength.LOW
            if impact.direction in (Direction.BULLISH, Direction.BEARISH):
                impact.direction = Direction.MIXED
                impact.transmission = _transmission_for(impact.asset, Direction.MIXED)
        if result.importance is EconomicImportance.VERY_HIGH:
            result.importance = EconomicImportance.MEDIUM

    # VERY_HIGH only for actual events, not commentary/speeches.
    if result.importance is EconomicImportance.VERY_HIGH and result.report_kind is not ReportKind.ACTUAL:
        if _re.search(r"\b(?:says|said|could|may|might|preview|forecast)\b", _title_low):
            result.importance = EconomicImportance.HIGH
            for impact in result.assets:
                if impact.strength is ImpactStrength.VERY_HIGH:
                    impact.strength = ImpactStrength.HIGH

    # General rule: US-China / trade export curbs and restrictions -> BEARISH for EQUITY.
    if _re.search(
        r"\b(?:export restrictions?|export controls?|export curbs?|chip curbs?|chip crackdown|trade war)\b",
        _title_low,
    ) and not _re.search(r"\b(?:ease|eases|eased|lift|lifts|lifted|relax|relaxes|relaxed|exempt)\b", _title_low):
        eq = next((a for a in result.assets if a.asset is Asset.EQUITY), None)
        if eq is not None:
            eq.direction = Direction.BEARISH
            if eq.strength is ImpactStrength.LOW:
                eq.strength = ImpactStrength.HIGH
            eq.transmission = _transmission_for(Asset.EQUITY, Direction.BEARISH)
        else:
            result.assets.append(AssetAnalysis(
                asset=Asset.EQUITY, direction=Direction.BEARISH, strength=ImpactStrength.HIGH,
                relevance=0.75, persistence=_persistence_from(result.category),
                reason="Trade/export restrictions risk-off -> BEARISH for EQUITY.",
                transmission=_transmission_for(Asset.EQUITY, Direction.BEARISH),
            ))
        # Export/chip restrictions must not trigger SILVER_INDUSTRIAL_DEMAND or crypto REGULATION_CLAMP.
        if not _re.search(r"\b(?:silver|xag|slv)\b", _title_low):
            ag = next((a for a in result.assets if a.asset is Asset.SILVER), None)
            if ag is not None and ag.direction is Direction.BULLISH:
                ag.direction = Direction.NEUTRAL
                ag.strength = ImpactStrength.LOW
        if not _re.search(r"\b(?:gold|xau|bullion|gld)\b", _title_low):
            au = next((a for a in result.assets if a.asset is Asset.GOLD), None)
            if au is not None and au.direction is Direction.MIXED:
                au.direction = Direction.NEUTRAL
                au.strength = ImpactStrength.LOW
        if not _re.search(r"\b(?:bitcoin|btc|xbt|crypto)\b", _title_low):
            bc = next((a for a in result.assets if a.asset is Asset.BITCOIN), None)
            if bc is not None and bc.direction is Direction.BEARISH:
                bc.direction = Direction.NEUTRAL
                bc.strength = ImpactStrength.LOW

    # General rule: corporate / institutional Bitcoin accumulation -> BULLISH for BTCUSD.
    if _re.search(r"\b(?:bitcoin|btc)\b", _title_low) and _re.search(
        r"\b(?:buying streak|buys\b|acquires\b|adds\b|accumulates\b|purchases\b)", _title_low
    ) and not _re.search(r"\b(?:sells?|sold|dumps?|unloads?|outflows?)\b", _title_low):
        btc = next((a for a in result.assets if a.asset is Asset.BITCOIN), None)
        if btc is not None and btc.direction in (Direction.NEUTRAL, Direction.MIXED):
            btc.direction = Direction.BULLISH
            if btc.strength is ImpactStrength.LOW:
                btc.strength = ImpactStrength.HIGH
            btc.transmission = _transmission_for(Asset.BITCOIN, Direction.BULLISH)

    _OPPOSING_CUES = (
        bool(_re.search(r"\b(?:dollar.*(?:eases?|softens?|falls?|drops?|weakens?|slides?)|weaker dollar|softer usd|dovish)\b", _title_low))
        and bool(_re.search(r"\b(?:hawkish|rate hike|hike bets|higher rates|tightening)\b", _title_low))
    ) or (
        bool(_re.search(r"\b(?:oversupply|glut)\b", _title_low))
        and bool(_re.search(r"\b(?:clash|mideast|middle east|risks?|war|disruption)\b", _title_low))
    )

    # General rule: resolve MIXED on clear macro cues or non-causal "ahead of" / recap wording.
    _HAS_HAWKISH_MACRO = bool(_re.search(
        r"\b(?:hawkish fed|rate[- ]hike bets?|rate[- ]hike prospects?|higher yields?|elevated (?:us )?yields?|lift yields?|lifts yields?|rising yields?)\b",
        _title_low,
    ))
    _HAS_AHEAD_OF_NO_CAUSE = bool(_re.search(
        r"\b(?:ahead of|at close of trade|stocks? advance|closed lower|closed higher|year-end outlook|outlook)\b|\bwhy is\b.*\bstock\b",
        _title_low,
    ))
    if not _OPPOSING_CUES:
        for impact in result.assets:
            if impact.direction is Direction.MIXED:
                if _HAS_HAWKISH_MACRO and impact.asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN, Asset.EQUITY):
                    impact.direction = Direction.BEARISH
                    if impact.strength is ImpactStrength.LOW:
                        impact.strength = ImpactStrength.HIGH
                    impact.transmission = _transmission_for(impact.asset, Direction.BEARISH)
                elif _HAS_AHEAD_OF_NO_CAUSE:
                    impact.direction = Direction.NEUTRAL
                    impact.strength = ImpactStrength.LOW

    # Supply obstacle / long-horizon guard: no OIL_SUPPLY_GLUT on future repair/rebuilding wording.
    if _re.search(
        r"\b(?:repairing|rebuilding|mammoth task|face\b.*\btask|struggl(?:e|es|ing) to boost|202[7-9]|203\d)\b",
        _title_low,
    ) and not _re.search(r"\b(?:opec\+?\s+(?:to\s+)?(?:boost|raise|increase)|saudi\s+(?:raises?|boosts?|increases?))\b", _title_low):
        oil = next((a for a in result.assets if a.asset is Asset.OIL), None)
        if oil is not None and oil.direction is Direction.BEARISH:
            oil.direction = Direction.NEUTRAL
            oil.strength = ImpactStrength.LOW

    # Strict final allowlist gate (heuristic only; LLM path untouched).
    _ASSET_DIRECT = {
        Asset.GOLD: r"\b(?:gold|xau|bullion|gld)\b",
        Asset.SILVER: r"\b(?:silver|xag|slv)\b",
        Asset.BITCOIN: r"\b(?:bitcoin|btc|xbt|crypto|ethereum|eth|sec\b.*\bcrypto)\b",
        Asset.OIL: r"\b(?:oil|crude|wti|brent|opec|eia|api crude|petroleum|barrel)\b",
        Asset.EQUITY: r"\b(?:s&p|spx|nasdaq|ndx|dow|wall street|us stocks|equities|stock market|russell)\b",
    }
    _NON_US_FX_CB = bool(_re.search(
        r"\b(?:canadian dollar|loonie|boc|bank of canada|new zealand dollar|nzd|rbnz|"
        r"australian dollar|rba|indonesian rupiah|indian rupee|turkish lira|boj|bank of japan|"
        r"ecb|boe|snb|pboc)\b",
        _title_low,
    ))
    _US_MACRO = bool(_re.search(
        r"\b(?:fed|fomc|powell|cpi|pce|ppi|nfp|payrolls?|jobless|unemployment|gdp|"
        r"inflation|real yields?|treasury yields?|bond yields?|us dollar|dollar index|dxy|"
        r"dollar|china.*demand|tariff|sanctions|export (?:restrictions?|controls?|curbs?)|chip (?:curbs?|crackdown)|"
        r"trade war|trade (?:truce|deal)|tariff pause|de-?escalation|ceasefire|truce|peace (?:deal|talks)|stimulus|"
        r"rate cuts?|dovish|easing|liquidity|inflows?|etf approval|strong data|supply disruption|"
        r"middle east|war|missile|strike|hormuz)\b",
        _title_low,
    ))
    _OPPOSING_CUES = (
        bool(_re.search(r"\b(?:dollar.*(?:eases?|softens?|falls?|drops?|weakens?|slides?)|weaker dollar|softer usd|dovish)\b", _title_low))
        and bool(_re.search(r"\b(?:hawkish|rate hike|hike bets|higher rates|tightening)\b", _title_low))
    ) or (
        bool(_re.search(r"\b(?:oversupply|glut)\b", _title_low))
        and bool(_re.search(r"\b(?:clash|mideast|middle east|risks?|war|disruption)\b", _title_low))
    )
    _NO_STOCK_NOISE = bool(_re.search(r"\b(?:stock falls|drug|fda rejects|acromegaly|water spills|copper mine)\b", _title_low))

    _HAS_US_MARKER = bool(_re.search(
        r"\b(?:us|u\.s\.|united states|american|nonfarm|non-farm|nfp|fed|fomc|treasury|bls|eia)\b",
        _title_low,
    ))
    _HAS_ACTUAL_FIGURES = bool(_re.search(r"\b(?:actual|forecast)\b", _title_low))
    _IS_FLAT_REACTION = (
        not _HAS_ACTUAL_FIGURES
        and bool(_re.search(r"\b(?:little changed|unchanged|steady after|flat|muted)\b", _title_low))
    )
    _IS_MAJOR_NON_US = (
        bool(_re.search(r"\b(?:eurozone|euro area|uk|british|boe|japan|japanese|boj|china|chinese|pboc)\b", _title_low))
        and bool(_re.search(r"\b(?:cpi|inflation|rate decision|interest rate|policy rate)\b", _title_low))
    )
    _HAS_NON_US_COUNTRY = bool(_re.search(
        r"\b(?:dutch|netherlands|belgian|belgium|french|france|german|germany|italian|italy|"
        r"spanish|spain|swedish|sweden|polish|poland|swiss|switzerland|australian|australia|"
        r"canadian|canada|new zealand|korean|south korea|taiwanese|taiwan|brazilian|brazil|"
        r"mexican|mexico|indian|india|indonesian|indonesia|turkish|turkey|russian|russia|"
        r"norwegian|norway|danish|denmark|finnish|finland|irish|ireland|portuguese|portugal|"
        r"greek|greece|czech|hungarian|hungary|south african)\b",
        _title_low,
    ))
    _IS_US_RELEASE = (
        result.report_kind is ReportKind.ACTUAL
        and bool(_re.search(r"\b(?:nonfarm|non-farm|nfp|payrolls?|unemployment|jobless|cpi|pce|ppi|gdp)\b", lowered))
        and not _HAS_NON_US_COUNTRY
        and not _NON_US_FX_CB
    )

    _ALLOWED_DIR_EVENTS = (
        "CENTRAL_BANK", "RATE_CUT", "RATE_HIKE", "FED_HAWKISH", "FED_DOVISH",
        "HAWKISH_POLICY", "DOVISH_POLICY", "WEAK_USD", "STRONG_USD",
        "INFLATION", "CPI", "PCE", "PPI", "JOBS", "NFP", "PAYROLL", "GDP", "YIELDS",
        "GEOPOLITICAL_DEESCALATION", "GEOPOLITICAL_ESCALATION", "GEOPOLITICAL_RISK", "WAR", "CEASEFIRE",
        "OIL_SUPPLY", "OPEC", "CRUDE_INVENTORY", "SUPPLY_DISRUPTION",
        "ETF_INFLOW", "ETF_OUTFLOW", "ETF_FLOW", "ETF_APPROVAL", "CRYPTO_REGULATION", "REGULATION",
        "EARNINGS", "GUIDANCE", "STIMULUS", "TARIFF", "TRADE",
    )
    _NOISE_HEADLINE = bool(_re.search(
        r"\b(?:elliott wave|price prediction|price forecast|technical analysis|stock price today|"
        r"perpetual futures|top \d+ .*stocks|best stocks|stocks to buy|stocks that may|"
        r"opinion:|why i think|so laughable|analyst forecasts?|financial planners?|cash-?maxx)\b",
        _title_low,
    ))
    _FX_PAIR_HEADLINE = bool(_re.search(
        r"\b(?:gbp/usd|eur/usd|aud/usd|nzd/usd|usd/jpy|usd/cad|usd/chf|gbp/jpy|eur/jpy)\b",
        _title_low,
    ))
    _MINING_HEADLINE = bool(_re.search(r"\b(?:mining|miner|miners|gold mine|silver mine|copper mine)\b", _title_low))

    for impact in result.assets:
        if impact.direction not in (Direction.BULLISH, Direction.BEARISH):
            continue
        if _IS_FLAT_REACTION:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        if (
            result.report_kind is ReportKind.ACTUAL
            and _HAS_NON_US_COUNTRY
            and not _HAS_US_MARKER
            and not _IS_MAJOR_NON_US
            and impact.asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN)
        ):
            impact.relevance = round(impact.relevance * 0.30, 3)
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        if _IS_US_RELEASE:
            continue
        named = bool(_re.search(_ASSET_DIRECT[impact.asset], _title_low))
        if _NO_STOCK_NOISE and not named:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        if _NON_US_FX_CB and not named:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        if _OPPOSING_CUES:
            impact.direction = Direction.MIXED
            impact.transmission = _transmission_for(impact.asset, Direction.MIXED)
            continue
        # Reject forecasts, listicles, opinion pieces, FX-pair outlooks on metals/BTC, and mining->Oil.
        if _NOISE_HEADLINE and not _IS_US_RELEASE:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        if _FX_PAIR_HEADLINE and impact.asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN) and not named:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        if _MINING_HEADLINE and impact.asset is Asset.OIL and not named:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        _rsn_up = (impact.reason or "").upper()
        _tp_match = _re.search(r"TRANSMISSION PATH:\s*([A-Z0-9_]+)", _rsn_up)
        _tp_name = _tp_match.group(1) if _tp_match else ""
        has_dir_event = bool(_tp_name) and any(tok in _tp_name for tok in _ALLOWED_DIR_EVENTS)
        if has_dir_event and ("EARNINGS" in _tp_name or "GUIDANCE" in _tp_name) and not named:
            if impact.asset is not Asset.EQUITY:
                has_dir_event = False
            elif not _re.search(
                r"\b(?:nvidia|apple|microsoft|amazon|google|alphabet|meta|tesla|mag ?7|mega-?cap|s&p|nasdaq|dow)\b",
                _title_low,
            ):
                has_dir_event = False
        if has_dir_event and "REGULATION" in _tp_name and impact.asset is Asset.BITCOIN and not named:
            has_dir_event = False
        if not named and not _US_MACRO and not has_dir_event:
            impact.direction = Direction.NEUTRAL
            impact.strength = ImpactStrength.LOW
            continue
        # Confidence gate: low-strength, low-relevance heuristic guesses stay NEUTRAL;
        # clear ACTUAL releases, VERY_HIGH events, and HIGH-strength signals are untouched.
        if (
            result.report_kind is not ReportKind.ACTUAL
            and impact.strength is ImpactStrength.LOW
            and impact.relevance < 0.50
        ):
            impact.direction = Direction.NEUTRAL

    # General rule: Silver follows Gold on pure US macro drivers (after allowlist gate).
    if _HAS_HAWKISH_MACRO and not _NON_US_FX_CB and not _OPPOSING_CUES:
        gold_imp = next((a for a in result.assets if a.asset is Asset.GOLD), None)
        silver_imp = next((a for a in result.assets if a.asset is Asset.SILVER), None)
        if gold_imp is not None and gold_imp.direction in (Direction.BULLISH, Direction.BEARISH):
            if silver_imp is not None and silver_imp.direction in (Direction.NEUTRAL, Direction.MIXED):
                silver_imp.direction = gold_imp.direction
                silver_imp.strength = gold_imp.strength
                silver_imp.transmission = _transmission_for(Asset.SILVER, gold_imp.direction)

    _apply_market_status_labels(result, published_at)

    result.relevance_score = max((a.relevance for a in result.assets), default=0.0)
    if not result.assets:
        # Routed to no asset: the item has no demonstrable transmission path to
        # any supported asset. This is a valid, expected outcome - it must not
        # be padded with a fallback asset just to produce a row.
        result.note = (
            f"Heuristic: no material intraday impact on "
            f"{'/'.join(Asset.values())}; recorded but excluded from asset scoring."
        )
    else:
        result.note = "Deterministic heuristic classification (no LLM key configured)."
    return result
# ==========================================================================
# LLM engine (any OpenAI-compatible provider)
# ==========================================================================
SYSTEM_PROMPT = """You are an intraday market microstructure analyst specialising in \
XAUUSD (gold), XAGUSD (silver), BTCUSD (bitcoin), EQUITY (S&P 500) and USOIL (WTI crude oil).

You receive a financial news headline and body published TODAY.

Classify the item. Critical rules:
1. Do NOT simply classify the tone of the article. Determine HOW the news \
actually transmits to the underlying asset price.
2. Do NOT assume every item affects these assets. If relevance is weak, say so.
3. Relationships are contextual, not absolute. "Hawkish Fed" is usually \
bearish gold, but not when driven by a recession shock that triggers safe-haven \
buying - judge the actual context in the article.
4. GOLD reacts to: Fed, rate expectations, REAL yields, Treasury yields, \
USD/DXY, inflation, employment, recession risk, MAJOR new geopolitical \
escalations (never routine battlefield updates), safe-haven demand, \
central-bank purchases, gold ETF flows, China/India demand, risk sentiment.
5. SILVER has BOTH precious-metal and industrial characteristics. Decide \
whether the item drives PRECIOUS demand, INDUSTRIAL demand, BOTH, or NEITHER. \
For geopolitics, react ONLY to major new geopolitical escalations (same threshold \
as gold), never routine war/combat updates.
6. BITCOIN: judge the actual regime. Do not automatically call it risk-on or \
risk-off. Consider monetary policy, real yields, USD, liquidity, equities/Nasdaq, \
spot bitcoin ETF flows, regulation, exchange hacks or failures, withdrawal \
freezes, stablecoin depegs, and institutional/retail adoption demand.
7. OIL (USOIL) reacts ONLY to:
   - Oil supply & balance: OPEC/OPEC+ output cuts or hikes, EIA/API crude \
inventory draws or builds (score SIGNED actual vs forecast: actual ABOVE \
forecast is BEARISH, actual BELOW forecast is BULLISH, negative numbers are \
draws; actual EQUALS forecast or NO forecast -> NEUTRAL, NEVER use Previous as \
forecast; if no numbers appear, score bigger/smaller-than-expected crude draw \
or build; NEVER read gasoline or distillate stocks as crude stocks), \
refinery/pipeline/field outages, sanctions or embargoes on oil exports/tankers, \
and oil demand-growth forecast revisions.
   - Geopolitics ONLY when crude production, energy/oil infrastructure, or \
oil/commercial shipping is explicitly threatened (e.g. Strait of Hormuz, \
Red Sea/Suez, tankers, pipelines, refineries, oil fields) -> BULLISH on \
disruption/escalation risk, BEARISH when de-escalation unwinds disruption \
risk; bare mentions of Russia, Iran, or military-use cargo ships count as NEUTRAL.
   - Demand & macro stress: China/industrial demand (BULLISH when strengthening, \
BEARISH when weakening), banking/credit stress (BEARISH), recession shock/cut (BEARISH).
   - ZERO cross-asset leakage: DO NOT apply broad risk-on/risk-off, USD/DXY, \
central bank policy, Treasury/real yields, CPI/inflation, jobs/NFP, liquidity, \
or metals/crypto/equity news directly to USOIL (score USOIL as NEUTRAL with \
magnitude 0.0 if relevant macro context, or omit if unrelated).
8. EQUITIES (EQUITY: US S&P 500/Nasdaq, Europe DAX/STOXX50/FTSE, Asia Nikkei/HSI/Nifty):
   - Dovish policy, liquidity easing (QE/liquidity injection), falling yields, \
cool inflation, earnings/guidance beats or raises, de-escalation, risk-on -> BULLISH.
   - Hawkish policy, liquidity tightening (QT), rising yields, hot inflation, \
recession-driven rate cuts, earnings/guidance misses or cuts, risk-off, banking \
stress, major geopolitical escalation, oil supply shocks -> BEARISH.
   - Strong or weak jobs reports ALONE (without a Fed/inflation/recession catalyst) -> MIXED.
   - Oil supply gluts/surpluses and USD/DXY moves alone -> NEUTRAL ("magnitude": 0.0).
9. ROUTINE WAR / BATTLEFIELD RULE: Routine battlefield updates with NO major \
new escalation and NO direct financial market link (e.g. tactical drone/missile \
strikes on logistics depots, military-use ships, artillery shelling, ongoing \
front-line combat, or troop movements) must be scored NEUTRAL ("magnitude": 0.0) \
across assets or return "assets": []. Major new escalations (wider war, ceasefire \
collapse, nuclear threats, attacks on oil tankers/chokepoints/energy grids, or \
sovereign sanctions) STILL score. Keep "event_title" canonical per conflict \
theater so repeated reports on the same fighting can be deduplicated.
10. Only intraday / day-trading relevance for TODAY. Ignore long-term, monthly \
or yearly implications.
11. NEGATION, REVERSALS, DENIALS & CORRECTIONS:
   - Reversed expectations MUST score the actual opposite meaning, NOT the bare
     keyword (e.g. "rate cut hopes fade" -> HAWKISH = BEARISH gold/silver/BTC/equity;
     "ceasefire talks collapse" -> GEOPOLITICAL RISK = BULLISH gold/silver/oil if
     energy threatened, BEARISH equity; "stimulus hopes fade" -> BEARISH silver/oil/equity;
     "OPEC cut deal collapses" -> BEARISH USOIL; "ETF approval hopes fade" -> BEARISH BTC).
   - Self-denials (a party denying its own plan or a rumour about itself, e.g.
     "Fed denies emergency cut report", "OPEC denies output cut rumour",
     "Binance denies withdrawal freeze"): score NEUTRAL (magnitude 0.0).
   - Disputed attacks or supply disruptions (one side reports an attack or
     supply disruption that another side denies, e.g. "Iran says mines hit five
     tankers in Strait of Hormuz, US denies any ships hit"): set verification
     to "UNVERIFIED" and still score the reported attack/disruption
     directionally at low weight (not zero/NEUTRAL).
   - Corrections or retractions ("CORRECTED:", "CORRECTION:", "RETRACTED:",
     "withdraws claim"): judge the corrected state, or NEUTRAL if withdrawn.
   - Rumours and hedged modal items ("may", "could", "might", "reportedly",
     "sources say", "rumour") MUST set verification to "UNVERIFIED".
12. Never invent numbers, prices or data not present in the text.
13. NEWS-ONLY HARD RULE: Do NOT score price moves alone, price ratios (gold/silver \
ratio), VIX or Fear & Greed gauges, chart/technical levels (SMA, RSI, VWAP, \
Fibonacci/Arc, flag patterns, support/resistance), options/futures positioning \
(0DTE, gamma squeeze, call/put walls, max pain, open interest, funding rates, \
short squeezes), OR market/on-chain flow data (liquidations, whale alerts or \
transfers, exchange inflows/outflows, stablecoin mints/redemptions).
- Valid crypto/financial news that STILL scores: exchange hacks, exchange failures \
or bankruptcies, customer withdrawal freezes, stablecoin depegs, ETF inflows or \
outflows, and retail or institutional adoption/demand.
- If an item ONLY reports those excluded price-derived or flow signals with NO \
fundamental news catalyst (including pure oil futures price settlements), return \
an EMPTY array: "assets": [].
- CAUSAL EXTRACTION RULE: If a headline uses a "Price Forecast" / "Outlook" \
wrapper OR pairs a price move with a fundamental news cause ("as ...", "on ...", \
"amid ...", "after ..."), DO NOT return "assets": [] — ignore the price/forecast \
framing and score ONLY the fundamental news catalyst (Fed, yields, USD/dollar, \
macro data, geopolitics, supply, ETF flows, demand/adoption, hacks/failures).

Return ONLY a JSON object with this exact schema:
{
  "category": EXACTLY one of these strings, nothing else:
    "Central Bank","Interest Rates","Inflation","Employment","GDP",
    "Treasury Yields","USD/DXY","Geopolitics","Risk Sentiment","ETF Flows",
    "Commodity Supply/Demand","Industrial Demand","China","Crypto Regulation",
    "Bitcoin ETF Flows","Crypto Market Flows","Oil/Energy","Equities",
    "Banking/Financial Stress","Other",
  "importance": "VERY_HIGH|HIGH|MEDIUM|LOW",
  "verification": "CONFIRMED|UNVERIFIED",
  "event_title": "canonical EVENT name (not a restatement of the headline)",
  "event_summary": "one sentence describing what happened",
  "relevance_score": 0.0-1.0,
  "assets": [
    {
      "asset": "XAUUSD|XAGUSD|BTCUSD|EQUITY|USOIL",
      "direction": "BULLISH|BEARISH|NEUTRAL|MIXED",
      "magnitude": 0.0-1.0,
      "horizon": "intraday|session|multi_day",
      "priced_in": true|false,
      "reason": "WHY this affects the asset - ONE line",
      "transmission": "the causal CHAIN using -> arrows",
      "metal_character": "PRECIOUS|INDUSTRIAL|BOTH|null",
      "event_type": "short tag e.g. FED_POLICY|CPI|GEOPOLITICS|OIL_SUPPLY|ETF_FLOW",
      "novelty": "new|repeat|update|rumour|denied",
      "expectation_surprise": "beat|miss|inline|none",
      "confidence": 0.0-1.0,
      "invalidation_condition": "what would negate this view (short line)"
    }
  ]
}

"assets" rules - read carefully:
- Keep these three cases strictly separate:
  1. IRRELEVANT or PURE PRICE/FLOW: If the item has NO genuine connection to
     gold, silver, bitcoin, equities or oil (e.g. a routine corporate earnings
     filing, a sports or box-office result, a medical deal, an isolated local
     story) OR only reports a price move, ratio, VIX, chart pattern, options
     positioning, liquidation, whale transfer, exchange inflow/outflow, or
     stablecoin mint/redemption without a news catalyst, return an EMPTY array:
     "assets": []. That is a correct and expected answer.
  2. RELEVANT BUT NO DIRECTIONAL SIGNAL: If the item explicitly discusses
     gold, silver, bitcoin, equities or oil (or directly touches their
     macro/policy/security drivers) BUT conveys no net intraday directional
     catalyst (e.g. unchanged policy as expected, a routine operational update,
     an already-patched flaw, or an explicitly denied rumour that only restores
     status quo), KEEP the relevant asset entry in "assets" with
     "direction": "NEUTRAL" and "magnitude": 0.0. Do NOT drop a relevant
     neutral asset into "assets": [], and do NOT force it BULLISH or BEARISH.
  3. CONFLICTING EVIDENCE: If the item presents competing bullish and bearish
     news drivers for an asset with no clear winner, KEEP the asset entry
     with "direction": "MIXED".
- Never list an asset twice. At most 5 entries, ordered by relevance descending.
- "magnitude" is YOUR conviction for that asset (0.0-1.0), not a probability.
- Set "priced_in": true when the market already expected this ("as expected",
  "in line with forecasts"); it reduces the weight the engine gives the item.
- Keep "reason" to ONE line and "transmission" under 40 words."""


def _coerce_enum(enum_cls, raw, fallback):
    try:
        return enum_cls(raw)
    except (ValueError, TypeError):
        return fallback


def _clamp(value, low: float = 0.0, high: float = 1.0) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return low
def _magnitude_to_strength(magnitude: float) -> ImpactStrength:
    """Map the model's own 0-1 conviction onto the strength bands."""
    if magnitude >= 0.75:
        return ImpactStrength.VERY_HIGH
    if magnitude >= 0.50:
        return ImpactStrength.HIGH
    if magnitude >= 0.25:
        return ImpactStrength.MEDIUM
    return ImpactStrength.LOW


def _horizon_to_persistence(horizon: str) -> float:
    """How long the model says the effect lasts -> a persistence weight."""
    return {"intraday": 0.45, "session": 0.75, "multi_day": 0.95}.get(
        horizon, 0.6)


async def _llm_call(system_prompt: str, user_prompt: str):
    """Indirection point so tests can stub the provider call."""
    return await llm_client.chat_json(system_prompt, user_prompt)


async def llm_analyze(title: str, body: str = "",
                      published_at=None) -> ArticleAnalysis:
    """
    Ask the LLM to classify, VALIDATE the response, retry once, then give up.

    Raises on persistent failure so :func:`analyze_article` can fall back to the
    deterministic heuristic engine. A malformed response is never partially
    trusted: it is either fully valid or it is discarded.

    Concurrency is limited by LLM_MAX_CONCURRENT.
    """
    from app.analysis.llm_schema import validate_llm_payload
    from app.config import settings

    body = (body or "")[:MAX_BODY_CHARS]
    user_prompt = (
        f"HEADLINE:\n{title}\n\n"
        f"ARTICLE BODY (may be truncated or empty):\n{body or '[not available]'}"
    )

    last_error: Exception | None = None
    for attempt in range(2):   # item 9: exactly one retry
        try:
            async with _llm_semaphore():
                raw = await _llm_call(SYSTEM_PROMPT, user_prompt)
            # Models occasionally key the map by asset instead of using a list.
            if isinstance(raw, dict) and isinstance(raw.get("assets"), dict):
                raw = {**raw, "assets": [
                    {"asset": k, **(v if isinstance(v, dict) else {})}
                    for k, v in raw["assets"].items()
                ]}
            data = validate_llm_payload(raw)
        except Exception as exc:   # noqa: BLE001 - any failure is retryable
            last_error = exc
            log.warning("LLM classification attempt %d/2 failed: %s",
                        attempt + 1, exc)
            continue

        result = ArticleAnalysis(mode="llm")
        result.category = data.category
        result.importance = _coerce_enum(
            EconomicImportance, data.importance, EconomicImportance.LOW)
        result.report_kind = detect_report_kind(f"{title} {body}")
        result.verification = data.verification
        result.event_title = (data.event_title or title)[:300]
        result.event_summary = (data.event_summary or "")[:500]
        result.relevance_score = data.relevance_score

        for entry in data.assets:
            # Relevance for the aggregate still comes from the category matrix
            # plus an explicit mention - the model does not get to invent how
            # much an asset should matter.
            rel = relevance_for(result.category, entry.asset, title)
            # NEWS-ONLY bias (Task 2): `priced_in` stays on the schema but is
            # constant and never scales strength/weight/score.
            result.assets.append(
                AssetAnalysis(
                    asset=entry.asset,
                    direction=Direction(entry.direction),
                    strength=_magnitude_to_strength(entry.magnitude),
                    relevance=rel,
                    persistence=_horizon_to_persistence(entry.horizon),
                    reason=entry.reason or f"{settings.llm_model}: {entry.asset}",
                    transmission=entry.transmission or _transmission_for(
                        entry.asset, Direction(entry.direction)),
                    metal_character=(entry.metal_character
                                     if entry.asset is Asset.SILVER else None),
                )
            )

        # Task 3: the surprise decides direction for actual-data reports,
        # whichever engine produced the candidate directions.
        _apply_release_surprise(result, f"{title} {body}")
        _apply_crude_inventory_rules(result, f"{title} {body}")
        _apply_geopolitical_guards(result, f"{title} {body}")
        _apply_equity_rules(result, f"{title} {body}")
        _apply_negation_and_denial_guards(result, f"{title} {body}")
        _apply_market_status_labels(result, published_at)

        # Step 2 safeguard: pure price/chart/ratio/VIX/options items with no
        # news catalyst must score zero weight (empty assets).
        from app.analysis import text_quality as tq
        from app.analysis.transmission_map import EventType, detect_event_types
        _full_text = f"{title} {body}"
        _has_news_event = any(
            e is not EventType.GENERAL_MACRO
            for e in detect_event_types(_full_text, result.category)
        )
        if tq.is_pure_price_derived(_full_text, has_news_event=_has_news_event):
            result.assets.clear()

        if not result.assets:
            # An EMPTY assets array is a VALID answer: the model is correctly
            # reporting no material intraday impact. It must not be discarded or
            # upgraded into a directional call.
            result.note = (f"{settings.llm_model}: no material intraday impact "
                           f"on {'/'.join(Asset.values())}.")
            return result

        result.note = f"Classified by {settings.llm_model} (validated)."
        return result

    raise RuntimeError(f"LLM classification failed after 2 attempts: {last_error}")


async def analyze_article(title: str, body: str = "",
                          published_at=None) -> tuple[ArticleAnalysis, bool, str]:
    """Public entry point. Returns (analysis, llm_ok, skip_reason). Never raises.
    
    skip_reason is one of: "ok", "batch_cap", "circuit_breaker", "timeout", "error"
    """
    from app.analysis import llm_client
    from app.config import settings

    if settings.has_llm:
        # Check circuit breaker before attempting LLM
        cb = llm_client.circuit_breaker()
        if cb.is_open:
            log.debug("LLM circuit breaker open - using heuristic for %r", title[:80])
            analysis = heuristic_analyze(title, body, published_at=published_at)
            analysis.note = "LLM circuit breaker open; heuristic fallback used."
            return analysis, False, "circuit_breaker"

        try:
            return await asyncio.wait_for(
                llm_analyze(title, body, published_at=published_at),
                timeout=LLM_PER_ARTICLE_TIMEOUT,
            ), True, "ok"
        except asyncio.TimeoutError:
            log.warning(
                "LLM analysis timed out after %.0fs for %r - "
                "using heuristic fallback",
                LLM_PER_ARTICLE_TIMEOUT, title[:80],
            )
            analysis = heuristic_analyze(title, body, published_at=published_at)
            analysis.note = (
                f"LLM timed out (>{LLM_PER_ARTICLE_TIMEOUT}s); heuristic fallback used."
            )
            return analysis, False, "timeout"
        except Exception as exc:  # noqa: BLE001 - fallback is mandatory
            log.warning("LLM analysis failed, using heuristic: %s", exc)
            analysis = heuristic_analyze(title, body, published_at=published_at)
            analysis.note = (
                f"LLM unavailable ({type(exc).__name__}); heuristic fallback used."
            )
            return analysis, False, "error"

    return heuristic_analyze(title, body, published_at=published_at), False, "no_llm_key"
