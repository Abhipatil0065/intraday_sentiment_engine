"""Display-only NO-TRADE ZONE banner computed from the economic calendar.

Zero effect on scoring, weights, or sentiment verdicts.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

IST = timezone(timedelta(hours=5, minutes=30))

DEFAULT_BEFORE_MIN = 5
DEFAULT_AFTER_MIN = 10
CALENDAR_STALE_MINUTES = 30.0

# Per-event (before_min, after_min) overrides.
EVENT_WINDOWS: tuple[tuple[str, int, int], ...] = (
    (r"\b(?:fomc|federal reserve rate|fed rate decision|nonfarm|non-farm|nfp|payrolls?)\b", 5, 30),
    (r"\b(?:cpi|consumer price|ecb|boe|boj|bank of england|bank of japan|european central bank)\b", 5, 15),
)

# Volatility-risk affected-asset mapping (broader than directional sentiment).
_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (r"\b(?:fomc|fed rate|federal reserve|powell)\b",
     ("Gold", "Silver", "Bitcoin", "Oil", "Equities"),
     "Broad USD, real-yield & liquidity repricing"),
    (r"\b(?:cpi|core cpi|pce|core pce|ppi|consumer price|producer price)\b",
     ("Gold", "Silver", "Bitcoin", "Equities", "Oil (may move)"),
     "Inflation reprices Fed rate path & real yields"),
    (r"\b(?:nonfarm|non-farm|nfp|payrolls?|jobless claims|unemployment rate)\b",
     ("Gold", "Silver", "Bitcoin", "Equities", "Oil (may move)"),
     "Labor strength shifts Fed expectations"),
    (r"\b(?:eia.*crude|crude\s+(?:oil\s+)?(?:inventor(?:y|ies)|stocks?))\b",
     ("Oil",),
     "Direct weekly US crude supply shock"),
    (r"\b(?:opec\+?)\b",
     ("Oil",),
     "Direct global crude supply decision"),
    (r"\b(?:ecb|boe|boj|european central bank|bank of england|bank of japan)\b",
     ("Gold", "Silver", "Equities"),
     "Major FX / DXY & global yield spillover"),
    (r"\b(?:china|chinese|caixin|pboc)\b.*\b(?:pmi|trade|rate|pboc|gdp)\b|\b(?:pboc)\b",
     ("Silver", "Oil", "Equities"),
     "China growth & industrial demand proxy"),
    (r"\b(?:gdp|retail sales|ism|pmi)\b",
     ("Gold", "Silver", "Bitcoin", "Oil", "Equities"),
     "Growth & risk-appetite repricing"),
)


def _aware_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


_FORCED_OIL_BANNER_RE = re.compile(
    r"\b(?:eia\b.*\bcrude|crude\s+(?:oil\s+)?(?:inventor(?:y|ies)|stocks?)|api\s+weekly\s+crude|opec\+?)\b",
    re.IGNORECASE,
)


def is_eia_crude_inventory(title: str) -> bool:
    return bool(_FORCED_OIL_BANNER_RE.search(title or ""))


def is_tracked_high_impact(event: Any) -> bool:
    title = getattr(event, "title", "") or ""
    if is_eia_crude_inventory(title):
        return True
    impact = str(getattr(event, "impact", "") or "").strip().lower()
    return impact == "high"


def affected_assets_for(title: str) -> tuple[tuple[str, ...], str]:
    low = (title or "").lower()
    for pat, assets, reason in _RULES:
        if re.search(pat, low):
            return assets, reason
    return ("Gold", "Silver", "Bitcoin", "Oil", "Equities"), "High-impact macro volatility"


def window_for(
    title: str,
    *,
    default_before_min: int = DEFAULT_BEFORE_MIN,
    default_after_min: int = DEFAULT_AFTER_MIN,
) -> tuple[int, int]:
    low = (title or "").lower()
    for pat, before_m, after_m in EVENT_WINDOWS:
        if re.search(pat, low):
            return before_m, after_m
    return default_before_min, default_after_min


def _fmt_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    return f"{m:02d}:{sec:02d}"


def build_no_trade_zone(
    events: Sequence[Any],
    *,
    now_utc: datetime | None = None,
    calendar_updated_utc: datetime | None = None,
    calendar_source: str = "forexfactory",
    from_cache: bool = False,
    default_before_min: int = DEFAULT_BEFORE_MIN,
    default_after_min: int = DEFAULT_AFTER_MIN,
) -> dict[str, Any]:
    now = _aware_utc(now_utc) or datetime.now(timezone.utc)
    updated = _aware_utc(calendar_updated_utc)
    age_min = (now - updated).total_seconds() / 60.0 if updated is not None else None
    stale = (len(events) == 0) or (age_min is not None and age_min > CALENDAR_STALE_MINUTES)

    prefix = "Calendar from cache, updated" if from_cache else "Calendar updated"
    if age_min is None:
        age_label = "Calendar age unknown"
    elif age_min < 1.0:
        age_label = f"{prefix} <1m ago"
    else:
        age_label = f"{prefix} {int(round(age_min))}m ago"

    active: list[dict[str, Any]] = []
    upcoming: list[tuple[datetime, Any]] = []

    for ev in events:
        if not is_tracked_high_impact(ev):
            continue
        when = _aware_utc(getattr(ev, "when_utc", None))
        if when is None:
            continue
        title = getattr(ev, "title", "") or "Scheduled Release"
        before_m, after_m = window_for(
            title,
            default_before_min=default_before_min,
            default_after_min=default_after_min,
        )
        start = when - timedelta(minutes=before_m)
        end = when + timedelta(minutes=after_m)
        if start <= now <= end:
            assets, reason = affected_assets_for(title)
            delta_s = (when - now).total_seconds()
            timing = f"in {_fmt_mmss(delta_s)}" if delta_s >= 0 else f"released {_fmt_mmss(-delta_s)} ago"
            active.append({
                "title": title,
                "time_ist": when.astimezone(IST).strftime("%H:%M IST"),
                "timing": timing,
                "affected_assets": list(assets),
                "reason": reason,
                "before_min": before_m,
                "after_min": after_m,
                "when_utc": when.isoformat(),
            })
        elif when > now:
            upcoming.append((when, ev))

    upcoming.sort(key=lambda x: x[0])
    next_rel = None
    if upcoming:
        w, ev = upcoming[0]
        title = getattr(ev, "title", "") or "Scheduled Release"
        assets, reason = affected_assets_for(title)
        next_rel = {
            "title": title,
            "time_ist": w.astimezone(IST).strftime("%H:%M IST"),
            "affected_assets": list(assets),
            "reason": reason,
            "line": f"Next high-impact release: {title} at {w.astimezone(IST).strftime('%H:%M IST')} ({', '.join(assets)})",
        }

    banner = ""
    if active:
        parts = [f"{a['title']} at {a['time_ist']} ({a['timing']})" for a in active]
        banner = "NO-TRADE ZONE: " + " | ".join(parts)

    warning = "Calendar data unavailable, no-trade zone not guaranteed" if stale else ""

    return {
        "active": bool(active),
        "banner": banner,
        "events": active,
        "next_release": next_rel,
        "calendar_source": calendar_source,
        "calendar_age_label": age_label,
        "calendar_stale": stale,
        "warning": warning,
    }
