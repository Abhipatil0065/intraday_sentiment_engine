"""
Timezone + trading-date helpers.

The TODAY-ONLY filter is the single most important correctness requirement:
we must never present yesterday's news as today's. All date maths in the
engine funnels through this module so there is exactly one definition of
"today" and one place to audit it.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from app.config import settings

log = logging.getLogger(__name__)

_TZ_ABBREV = {
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "ET": "America/New_York",
    "EASTERN": "America/New_York",
    "GMT": "Europe/London",
    "BST": "Europe/London",
    "UTC": "UTC",
    "Z": "UTC",
    "IST": "Asia/Kolkata",
    "CEST": "Europe/Berlin",
    "CET": "Europe/Berlin",
    "JST": "Asia/Tokyo",
    "HKT": "Asia/Hong_Kong",
    "AEST": "Australia/Sydney",
}


def market_tz() -> ZoneInfo:
    return ZoneInfo(settings.market_timezone)


IST = ZoneInfo("Asia/Kolkata")
NY_TZ = ZoneInfo("America/New_York")
MARKET_CLOSED_LABEL = "market closed"
_CLOSED_WEEKEND_ASSETS = frozenset({"XAUUSD", "XAGUSD", "USOIL", "EQUITY"})


def ist_tz() -> ZoneInfo:
    """Authoritative Indian Standard Time zone for weekday / Asia-open checks."""
    return IST


def is_ny_market_closed(at: datetime | None = None) -> bool:
    """True from Friday 17:00 to Sunday 18:00 America/New_York time."""
    ref = at or now_utc()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    ny = ref.astimezone(NY_TZ)
    wd = ny.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    if wd == 4:
        return ny.hour >= 17
    if wd == 5:
        return True
    if wd == 6:
        return ny.hour < 18
    return False


def market_status_label(asset: str | object, at: datetime | None = None) -> str:
    """Return 'market closed' for Gold/Silver/Oil/Equity during Fri 17:00-Sun 18:00 NY; '' otherwise."""
    val = getattr(asset, "value", asset)
    if str(val) in _CLOSED_WEEKEND_ASSETS and is_ny_market_closed(at):
        return MARKET_CLOSED_LABEL
    return ""


def display_tz() -> ZoneInfo:
    return ZoneInfo(settings.display_timezone)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_market() -> datetime:
    """Current wall-clock time in the market timezone."""
    return now_utc().astimezone(market_tz())


def market_today() -> date:
    """The trading date used by the TODAY-ONLY filter."""
    return now_market().date()


def is_market_weekday(now: datetime | None = None) -> bool:
    """
    True when today in Indian Standard Time (Asia/Kolkata) is Monday-Friday.

    Using IST ensures Monday's Asian trading session (beginning 00:00 IST,
    Sunday evening in US/UTC) is never skipped even when MARKET_TIMEZONE is
    configured to America/New_York. Saturday (weekday 5) and Sunday
    (weekday 6) in IST are weekend days. ``now`` is injectable so unit tests
    can pin a specific timestamp instead of the wall clock.
    """
    ref = now or now_utc()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    return ref.astimezone(IST).weekday() < 5


def market_day_start_utc(now: datetime | None = None) -> datetime:
    """
    The UTC instant at which today's market session began.

    Market-local midnight converted to UTC. This is the ONE boundary that
    decides where the trading day starts, so the news feed, the sentiment
    recompute and the article counter cannot drift apart.

    ``published_at_utc`` is what gets compared against this, never a stored
    "is today" flag: that flag is written once at ingest and never recomputed,
    so it silently accumulates yesterday's headlines on a long-running process.
    """
    ref = now or now_utc()
    local = ref.astimezone(market_tz())
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.astimezone(timezone.utc)


def resolve_tz(raw: str | None) -> timezone | None:
    """
    Resolve an arbitrary timezone string.

    Handles IANA names ("Europe/London"), common abbreviations ("EDT") and
    fixed offsets ("+05:30"). Returns None when unresolvable - the caller
    must then treat the timestamp as UNVERIFIED rather than guess.
    """
    if not raw:
        return None
    candidate = str(raw).strip()
    upper = candidate.upper()
    if upper in _TZ_ABBREV:
        candidate = _TZ_ABBREV[upper]
# --- timestamp parsing / display helpers -----------------------------------
# Re-exported from timestamp_parse to maintain a single public API in timeutils.
from app.utils.timestamp_parse import (
    parse_timestamp,
    age_hours,
    within_max_age,
    within_rolling_window,
    is_today,
    is_within_market_day,
)


def describe_for_display(utc_dt: datetime | None) -> str:
    if utc_dt is None:
        return "Data unavailable."
    return utc_dt.astimezone(display_tz()).strftime("%Y-%m-%d %H:%M:%S %Z")


def local_clock(utc_dt: datetime | None) -> str:
    """HH:MM in the display timezone - used heavily by the news feed."""
    if utc_dt is None:
        return "--:--"
    return utc_dt.astimezone(display_tz()).strftime("%H:%M")


def stamp() -> str:
    return now_utc().astimezone(display_tz()).strftime("%H:%M:%S")