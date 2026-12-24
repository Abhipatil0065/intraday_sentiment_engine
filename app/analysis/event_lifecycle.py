"""Deterministic event lifecycle, uncertainty, and provenance helpers.

Zero scoring side effects: this module only inspects stored event/article/impact
records to produce transparent event-level intelligence for read-only API views.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence


def _to_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def classify_lifecycle(
    *,
    article_count: int,
    first_seen_utc: datetime | None,
    last_updated_utc: datetime | None,
    supporting_sources: Sequence[str],
    contradictory_sources: Sequence[str],
    confirmed_by_followup: bool = False,
    is_retracted: bool = False,
    now_utc: datetime | None = None,
    old_after_hours: float = 12.0,
) -> str:
    """Return a deterministic lifecycle state from available event history.

    States: CONTRADICTED | RESOLVED | OLD | CONFIRMED | UPDATED | DEVELOPING | REPEATED | NEW
    """
    now = _to_utc(now_utc) or datetime.now(timezone.utc)
    first = _to_utc(first_seen_utc)
    last = _to_utc(last_updated_utc) or first

    if is_retracted:
        return "RESOLVED"
    if supporting_sources and contradictory_sources:
        return "CONTRADICTED"
    if last is not None and (now - last).total_seconds() / 3600.0 >= old_after_hours:
        return "OLD"
    if confirmed_by_followup or len(supporting_sources) >= 2:
        return "CONFIRMED"
    if article_count > 1 and len(supporting_sources) <= 1 and first is not None and last is not None:
        if (last - first).total_seconds() > 60:
            return "UPDATED"
        return "REPEATED"
    if article_count > 1:
        return "DEVELOPING"
    return "NEW"


def compute_uncertainty(
    *,
    bull_count: int,
    bear_count: int,
    neutral_count: int,
    distinct_sources: int,
) -> dict:
    """Compute a transparent, uncalibrated uncertainty breakdown (0.0-1.0).

    Never presented as a calibrated probability.
    """
    directional = bull_count + bear_count
    total = directional + neutral_count
    if total == 0:
        return {
            "score": 1.0,
            "level": "HIGH",
            "reason": "no_evidence",
            "calibrated": False,
        }
    conflict = (2.0 * min(bull_count, bear_count) / directional) if directional > 0 else 0.0
    neutral_share = neutral_count / total
    single_source_penalty = 0.25 if distinct_sources <= 1 else 0.0
    score = round(min(1.0, max(0.0, 0.55 * conflict + 0.35 * neutral_share + single_source_penalty)), 3)
    level = "HIGH" if score >= 0.65 else ("MEDIUM" if score >= 0.35 else "LOW")
    return {
        "score": score,
        "level": level,
        "conflict_ratio": round(conflict, 3),
        "neutral_share": round(neutral_share, 3),
        "single_source": distinct_sources <= 1,
        "calibrated": False,
    }


def split_sources(
    entries: Sequence[tuple[str, str]],
) -> tuple[list[str], list[str]]:
    """Split ``(source_name, direction)`` pairs into unique supporting & contradictory lists.

    Syndicated duplicates from the same source are deduplicated case-insensitively.
    """
    sup_seen: set[str] = set()
    con_seen: set[str] = set()
    supporting: list[str] = []
    contradictory: list[str] = []
    for raw_src, raw_dir in entries:
        src = str(raw_src or "").strip()
        if not src:
            continue
        key = src.lower()
        d = str(raw_dir or "").upper()
        if d == "BULLISH":
            if key not in sup_seen:
                sup_seen.add(key)
                supporting.append(src)
        elif d == "BEARISH":
            if key not in con_seen:
                con_seen.add(key)
                contradictory.append(src)
    # Only treat opposite-side sources as contradictory when both sides exist;
    # otherwise all unique directional sources support the single consensus direction.
    if not supporting and contradictory:
        return contradictory, []
    return supporting, contradictory
