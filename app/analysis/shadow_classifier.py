"""
SHADOW HEADLINE CLASSIFIER (development only - logged, not published).

For each headline and each asset, decides:
  1. Surprise: better / worse / as expected - uses forecast or previous value
     ONLY if really present in the text. Never invents one.
  2. Novelty: new event / update / repeat - counts one event once via the
     canonical event_title and the UPDATE_WINDOW_HOURS gate.
  3. Impact path: how the news affects THIS asset (bad news for stocks can be
     good news for gold) - via the per-asset transmission map.
  4. Certainty: confirmed fact / official comment / rumour / opinion - via
     the verification field.
  5. Already expected: if the news says it was widely expected ("as expected",
     "in line with", "priced in"), gives low weight via priced_in_multiplier.

If the direction is unclear, returns NEUTRAL.

Runs in shadow mode: results are appended to logs/shadow_classifier.jsonl
and are NOT written to the database or used in scoring. The existing pipeline
and bias_snapshots are untouched.

Reuse, not double-counting:
  * Surprise      -> release_surprise.parse_all() + combine_prints_for_asset()
  * Impact path   -> transmission_map.resolve() per-asset transmission
  * Certainty     -> cue_rules.detect_verification() (CONFIRMED/UNVERIFIED)
  * Already expected -> text_quality.priced_in_multiplier() + PRICED_IN_CUES
  * Novelty       -> NEW: canonical event_title dedup within UPDATE_WINDOW_HOURS
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from app.analysis import text_quality as tq
from app.analysis.asset_relevance import relevant_assets
from app.analysis.cue_rules import (
    detect_category, detect_importance, detect_verification,
    detect_report_kind, TRANSMISSION,
)
from app.analysis.release_surprise import (
    parse_all, combine_prints_for_asset, direction_for,
)
from app.analysis.text_quality import priced_in_multiplier, PRICED_IN_CUES
from app.analysis.transmission_map import (
    resolve, measure_cue_magnitude, ResolvedImpact,
    EventType, detect_event_types,
)
from app.config import settings
from app.logging_conf import get_logger
from app.models.enums import (
    Asset, Direction, EconomicImportance, Verification,
    NewsCategory, ReportKind,
)

log = get_logger(__name__)

SHADOW_LOG_PATH = Path("logs/shadow_classifier.jsonl")


def clear_shadow_log() -> None:
    """Clear the shadow log file (used before batch testing to avoid
    false 'repeat' novelty detections from prior runs)."""
    SHADOW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SHADOW_LOG_PATH.exists():
        SHADOW_LOG_PATH.unlink()

# Map verification enum to certainty label for the shadow report.
_CERTAINTY_LABELS: dict[Verification, str] = {
    Verification.CONFIRMED: "confirmed",
    Verification.UNVERIFIED: "rumour",
}

# Surprise labels.
_SURPRISE_BETTER = ("better", "beat", "beats", "above", "higher", "stronger",
                    "surge", "surges", "jump", "jumps", "rally", "rallies",
                    "gain", "gains", "rise", "rises", "climb", "climbs")
_SURPRISE_WORSE = ("worse", "miss", "misses", "below", "lower", "weaker",
                   "plunge", "plunges", "drop", "drops", "fall", "falls",
                   "tumble", "tumbles", "slump", "slumps", "sink", "sinks")
_SURPRISE_AS_EXPECTED = ("as expected", "in line with", "as forecast",
                         "as anticipated", "widely anticipated", "as predicted",
                         "meets expectations", "priced in", "fully priced",
                         "no surprise")


@dataclass
class ShadowAssetVerdict:
    """Per-asset shadow classification result."""
    asset: str
    direction: str          # BULLISH | BEARISH | NEUTRAL | MIXED
    confidence: float       # 0.0 - 1.0
    surprise: str           # better | worse | as_expected | unknown
    novelty: str            # new | update | repeat
    impact_path: str        # human-readable transmission chain
    certainty: str          # confirmed | official | rumour | opinion
    already_expected: bool  # True if headline says widely expected
    reason: str             # one-line explanation


@dataclass
class ShadowHeadlineResult:
    """Shadow classification for one headline across all assets."""
    headline_id: int
    title: str
    body: str
    published_at_utc: str
    category: str
    importance: str
    verification: str
    report_kind: str
    assets: list[ShadowAssetVerdict]
    overall_reason: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_shadow_log(result: ShadowHeadlineResult) -> None:
    """Append one shadow result to the JSONL log (shadow mode - not published)."""
    SHADOW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SHADOW_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result), default=str) + "\n")


def _detect_novelty(title: str, body: str, category: NewsCategory,
                    published_at: str) -> str:
    """
    Decide novelty: new / update / repeat.

    Uses the canonical event_title (first 80 chars of title, normalised) as the
    event key, and checks whether the same event appeared within
    UPDATE_WINDOW_HOURS. Reads prior events from the shadow log itself (not the
    DB, so shadow mode stays pure) - falls back to "new" if no history.
    """
    # Normalise the event key from the title
    text = f"{title} {body or ''}".lower()
    event_key = title.strip()[:80].lower()

    # Check shadow log for recent same-event
    window_hours = float(settings.update_window_hours)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)

    if SHADOW_LOG_PATH.exists():
        try:
            with SHADOW_LOG_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    entry_ts = entry.get("published_at_utc", "")
                    if not entry_ts:
                        continue
                    try:
                        entry_dt = datetime.fromisoformat(entry_ts)
                    except ValueError:
                        continue
                    # Normalise both to naive for comparison
                    if entry_dt.tzinfo is not None:
                        entry_dt = entry_dt.replace(tzinfo=None)
                    if entry_dt < cutoff.replace(tzinfo=None):
                        continue
                    if entry.get("title", "").strip()[:80].lower() == event_key:
                        return "repeat"
        except OSError:
            pass

    # Check body for update cues
    update_cues = ("update", "updates", "revised", "revision", "follow-up",
                   "followup", "latest", "developing", "breaking")
    if any(cue in text for cue in update_cues):
        return "update"

    return "new"


def _detect_surprise(title: str, body: str) -> tuple[list, str, Optional[float], Optional[float]]:
    """
    Detect surprise from scheduled-data prints in the text.

    Returns (prints, headline_surprise_label, actual, expectation) where:
      - prints: list of ReleasePrint objects from parse_all()
      - headline_surprise_label: better/worse/as_expected/unknown (headline-level)
      - actual: the actual value from the first print with an expectation
      - expectation: forecast or previous from that print

    Never invents an expectation - if no print has forecast/previous, returns
    empty prints and "unknown".
    """
    text = f"{title} {body or ''}"
    prints = parse_all(text)

    # Headline-level surprise label (from keyword cues or first print)
    if prints:
        for p in prints:
            if p.forecast is not None or p.previous is not None:
                actual = float(p.actual)
                expectation = p.forecast if p.forecast is not None else p.previous
                exp_val = float(expectation) if expectation is not None else None
                diff = actual - exp_val if exp_val is not None else None

                if diff is not None:
                    if diff > 0:
                        return prints, "better", actual, exp_val
                    elif diff < 0:
                        return prints, "worse", actual, exp_val
                    else:
                        return prints, "as_expected", actual, exp_val
                else:
                    return prints, "as_expected", actual, None

        # Prints exist but none has an expectation
        return prints, "unknown", None, None

    # No scheduled-data print - fall back to keyword cues
    lowered = text.lower()
    priced_count = sum(1 for c in PRICED_IN_CUES if tq.contains_cue(lowered, c))
    if priced_count > 0:
        return prints, "as_expected", None, None

    surprise_count = sum(1 for c in tq.SURPRISE_CUES if tq.contains_cue(lowered, c))
    if surprise_count > 0:
        better_count = sum(1 for c in _SURPRISE_BETTER if c in lowered)
        worse_count = sum(1 for c in _SURPRISE_WORSE if c in lowered)
        if better_count > worse_count:
            return prints, "better", None, None
        elif worse_count > better_count:
            return prints, "worse", None, None
        return prints, "as_expected", None, None

    return prints, "unknown", None, None


def _transmission_str(asset: Asset, direction: Direction,
                      dominant: Optional[EventType]) -> str:
    """Build a human-readable transmission chain string."""
    if direction in (Direction.BULLISH, Direction.BEARISH):
        return TRANSMISSION[direction.value].get(
            asset, f"{dominant.value if dominant else 'news'} -> {asset.value}")
    return ("No dominant directional transmission path; treated as a neutral "
            f"intraday input for {asset.value}.")


def _classify_asset(headline: str, body: str, asset: Asset,
                    category: NewsCategory, verification: Verification,
                    surprise: str, prints: list,
                    novelty: str, already_expected: bool,
                    resolved: dict) -> ShadowAssetVerdict:
    """Classify one headline for one asset using all 5 factors."""
    impact = resolved.get(asset)
    if impact is None:
        return ShadowAssetVerdict(
            asset=asset.value,
            direction="NEUTRAL",
            confidence=0.0,
            surprise=surprise,
            novelty=novelty,
            impact_path="No transmission path for this asset.",
            certainty=_certainty_label(verification),
            already_expected=already_expected,
            reason=f"No demonstrable impact path for {asset.value}.",
        )

    # --- Certainty ---
    certainty = _certainty_label(verification)

    # --- Already expected weight ---
    # priced_in_multiplier already accounts for "as expected" cues.
    # If already_expected is True, we cap confidence.
    confidence_cap = 1.0
    if already_expected:
        confidence_cap = float(settings.priced_in_floor)  # 0.25

    # --- Impact path ---
    impact_path = _transmission_str(asset, impact.direction, impact.dominant)

    # --- Direction: start from transmission map cue direction ---
    direction = impact.direction
    surprise_weight_val = 1.0

    # If we have scheduled-data prints, use combine_prints_for_asset() to get
    # the per-asset surprise-adjusted direction (reuse from Task 3).
    if prints:
        surprise_dir, sw = combine_prints_for_asset(
            asset, prints, direction,
            use_equity_column=(asset is Asset.EQUITY),
            text=f"{headline} {body or ''}")
        direction = surprise_dir
        surprise_weight_val = sw

    # --- Convert Direction enum to string ---
    dir_str = direction.value if isinstance(direction, Direction) else str(direction)

    # --- Confidence: scale by evidence (cue weight) and surprise ---
    evidence = float(impact.evidence)  # 0.0-1.5, already clamped in resolve()
    # When a surprise print drove the direction, use its weight instead of cue evidence
    confidence_base = max(evidence, surprise_weight_val) / 1.5
    confidence = min(confidence_base, 1.0) * confidence_cap

    # If surprise is unknown and no clear evidence, reduce confidence
    if surprise == "unknown" and evidence < 0.30:
        confidence *= 0.5

    # If direction is NEUTRAL or MIXED, confidence reflects uncertainty
    if direction == Direction.NEUTRAL:
        confidence = min(confidence, 0.3)
    elif direction == Direction.MIXED:
        confidence = min(confidence, 0.5)

    # Build reason
    reason_parts = [f"{impact.dominant.value if impact.dominant else category.value} for {asset.value}."]
    if surprise != "unknown":
        reason_parts.append(f"Surprise: {surprise}.")
    if already_expected:
        reason_parts.append("Already expected - low weight.")
    if novelty == "repeat":
        reason_parts.append("Repeat event - counted once.")
    reason = " ".join(reason_parts)

    return ShadowAssetVerdict(
        asset=asset.value,
        direction=dir_str,
        confidence=round(confidence, 3),
        surprise=surprise,
        novelty=novelty,
        impact_path=impact_path,
        certainty=certainty,
        already_expected=already_expected,
        reason=reason,
    )


def _certainty_label(verification: Verification) -> str:
    """Map Verification enum to certainty label."""
    if verification == Verification.CONFIRMED:
        return "confirmed"
    if verification == Verification.UNVERIFIED:
        return "rumour"
    return "opinion"


def classify_headline_shadow(title: str, body: str = "",
                             published_at_utc: str = "",
                             headline_id: int = 0) -> ShadowHeadlineResult:
    """
    Classify one headline in shadow mode.

    Returns a ShadowHeadlineResult with per-asset verdicts. Does NOT write to
    the database - only appends to the shadow log file.
    """
    text = f"{title} {body or ''}".strip()

    # --- Article-level classification (reuse existing functions) ---
    category = detect_category(text)
    importance = detect_importance(text, category)
    verification = detect_verification(text)
    report_kind = detect_report_kind(text)

    # --- Per-asset resolution (reuse transmission map) ---
    cue_magnitude = measure_cue_magnitude(text)
    resolved = resolve(text, category, cue_magnitude)

    # --- Novelty ---
    novelty = _detect_novelty(title, body, category, published_at_utc)

    # --- Already expected (priced_in) ---
    already_expected = priced_in_multiplier(text) < 1.0

    # --- Detect surprise (headline-level, not per-asset) ---
    prints, surprise, _, _ = _detect_surprise(title, body)

    # --- Per-asset classification ---
    asset_verdicts: list[ShadowAssetVerdict] = []
    for asset in Asset:
        verdict = _classify_asset(
            title, body, asset, category, verification,
            surprise, prints,
            novelty, already_expected, resolved,
        )
        asset_verdicts.append(verdict)

    # --- Overall reason ---
    directional_assets = [v for v in asset_verdicts
                          if v.direction in ("BULLISH", "BEARISH")]
    if directional_assets:
        top = directional_assets[0]
        overall_reason = (f"{category.value} -> {top.direction} for {top.asset}; "
                          f"certainty={top.certainty}, surprise={top.surprise}, "
                          f"novelty={top.novelty}.")
    else:
        overall_reason = (f"{category.value} - no directional signal for any "
                          f"asset (certainty={_certainty_label(verification)}).")

    result = ShadowHeadlineResult(
        headline_id=headline_id,
        title=title,
        body=body or "",
        published_at_utc=published_at_utc,
        category=category.value,
        importance=importance.value,
        verification=verification.value,
        report_kind=report_kind.value,
        assets=asset_verdicts,
        overall_reason=overall_reason,
    )

    # --- Shadow mode: log only, do not publish ---
    _append_shadow_log(result)

    return result


def classify_batch_shadow(headlines: list[dict],
                          limit: int = 200) -> list[ShadowHeadlineResult]:
    """
    Classify a batch of headlines in shadow mode.

    ``headlines`` is a list of dicts with keys: id, title, body, published_at_utc.
    Returns list of ShadowHeadlineResult.
    """
    results: list[ShadowHeadlineResult] = []
    for i, h in enumerate(headlines[:limit]):
        result = classify_headline_shadow(
            title=h.get("title", ""),
            body=h.get("body", ""),
            published_at_utc=h.get("published_at_utc", ""),
            headline_id=h.get("id", i),
        )
        results.append(result)
    return results


def load_headlines_from_db(db_path: str = "data/intraday_sentiment.db",
                           limit: int = 200) -> list[dict]:
    """Load past headlines from the database for shadow testing."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT id, title, body, published_at_utc, category, importance,
               verification, report_kind, relevance_score, analysis_mode
        FROM news_article
        ORDER BY published_at_utc DESC
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows
