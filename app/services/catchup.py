"""Startup and sleep/wake catch-up planning and status summary."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from app.utils.timestamp_parse import parse_timestamp

CATCHUP_RECENT_HOURS = 4.0
WAKE_DRIFT_THRESHOLD_SECONDS = 300.0

_last_catchup: dict[str, Any] | None = None


def _aware_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as e.g. '5h 20m', '2d 3h 10m', or '45m'."""
    total_min = max(0, int(round(seconds / 60.0)))
    days, rem = divmod(total_min, 1440)
    hours, mins = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {mins}m"
    if hours > 0:
        return f"{hours}h {mins}m"
    return f"{mins}m"


def detect_sleep_wake(
    wall_delta_seconds: float,
    mono_delta_seconds: float,
    *,
    threshold_seconds: float = WAKE_DRIFT_THRESHOLD_SECONDS,
) -> bool:
    """True only when wall clock jumped ahead of monotonic clock (sleep/hibernate).

    A slow cycle advances BOTH wall clock and monotonic clock together, so
    ``wall_delta - mono_delta`` stays near zero and never triggers a false wake.
    """
    return (wall_delta_seconds - mono_delta_seconds) > threshold_seconds


def plan_catchup(
    articles: Sequence[Any],
    *,
    now_utc: datetime,
    downtime_seconds: float,
    llm_budget: int = 15,
    recent_hours: float = CATCHUP_RECENT_HOURS,
) -> dict[str, Any]:
    """Partition catch-up articles into recent (<=4h) and older (>4h) buckets.

    Preserves each article's real publication timestamp. Allocates ``llm_budget``
    to recent items first (newest first); older items use keywords first and
    only receive spare LLM capacity.
    """
    now = _aware_utc(now_utc) or datetime.now(timezone.utc)
    recent_cutoff = recent_hours * 3600.0

    parsed: list[tuple[Any, datetime | None]] = []
    for art in articles:
        pub = getattr(art, "published_at_utc", None) or getattr(art, "published_at", None)
        if pub is None:
            raw = getattr(art, "published_raw", None)
            if raw:
                pub, _ = parse_timestamp(raw)
        parsed.append((art, _aware_utc(pub)))

    recent: list[tuple[Any, datetime]] = []
    older: list[tuple[Any, datetime | None]] = []
    for art, pub in parsed:
        if pub is not None and (now - pub).total_seconds() <= recent_cutoff:
            recent.append((art, pub))
        else:
            older.append((art, pub))

    # Newest first within each bucket.
    recent.sort(key=lambda x: x[1], reverse=True)
    older.sort(key=lambda x: x[1] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

    budget = max(0, int(llm_budget))
    recent_llm = recent[:budget]
    recent_heuristic = recent[budget:]
    spare = max(0, budget - len(recent_llm))
    older_llm = older[:spare]
    older_heuristic = older[spare:]

    all_pubs = [pub for _, pub in parsed if pub is not None]
    oldest_utc = min(all_pubs) if all_pubs else None
    history_span = (now - oldest_utc).total_seconds() if oldest_utc is not None else 0.0
    history_gap_warning = bool(oldest_utc is not None and downtime_seconds > history_span)

    total = len(articles)
    oldest_str = oldest_utc.strftime("%H:%M") if oldest_utc is not None else "n/a"
    offline_str = format_duration(downtime_seconds)
    line = f"Catch-up: offline {offline_str}, {total} articles processed, oldest available news {oldest_str}"
    if history_gap_warning:
        line += " (warning: gap exceeds feed history; some news may be missing)"

    return {
        "downtime_seconds": round(max(0.0, downtime_seconds), 1),
        "offline_label": offline_str,
        "total_articles": total,
        "recent_count": len(recent),
        "older_count": len(older),
        "recent_llm_count": len(recent_llm),
        "recent_heuristic_count": len(recent_heuristic),
        "older_llm_count": len(older_llm),
        "older_heuristic_count": len(older_heuristic),
        "oldest_available_utc": oldest_utc.isoformat() if oldest_utc else None,
        "history_gap_warning": history_gap_warning,
        "dashboard_line": line,
        "llm_queue": [a for a, _ in recent_llm] + [a for a, _ in older_llm],
        "heuristic_queue": [a for a, _ in recent_heuristic] + [a for a, _ in older_heuristic],
    }


def record_catchup(summary: dict[str, Any]) -> None:
    """Store the most recent catch-up summary for /api/dashboard."""
    global _last_catchup
    _last_catchup = dict(summary)


def get_last_catchup() -> dict[str, Any] | None:
    """Return a copy of the most recent catch-up summary, if any."""
    return dict(_last_catchup) if _last_catchup is not None else None
