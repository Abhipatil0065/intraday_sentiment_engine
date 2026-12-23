"""Tests for display-only NO-TRADE ZONE banner."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.analysis.economic_impact import CalendarEvent
from app.analysis.no_trade_zone import build_no_trade_zone


def _ev(title: str, when: datetime, impact: str = "High", country: str = "USD") -> CalendarEvent:
    return CalendarEvent(title=title, country=country, when_utc=when, impact=impact)


def test_active_window_before_and_after_and_clears():
    rel = datetime(2026, 12, 23, 13, 30, tzinfo=timezone.utc)
    ev = _ev("US Retail Sales", rel)

    # -5 min: active
    z_pre = build_no_trade_zone([ev], now_utc=rel - timedelta(minutes=5), calendar_updated_utc=rel - timedelta(minutes=7))
    assert z_pre["active"] is True
    assert "NO-TRADE ZONE:" in z_pre["banner"]
    assert z_pre["calendar_stale"] is False

    # +10 min: active
    z_post = build_no_trade_zone([ev], now_utc=rel + timedelta(minutes=10), calendar_updated_utc=rel)
    assert z_post["active"] is True

    # +11 min: cleared
    z_after = build_no_trade_zone([ev], now_utc=rel + timedelta(minutes=11), calendar_updated_utc=rel)
    assert z_after["active"] is False


def test_per_event_overrides():
    rel = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc)
    fomc = _ev("FOMC Rate Decision", rel)
    cpi = _ev("US CPI y/y", rel)

    # FOMC still active at +25 min (30m override)
    assert build_no_trade_zone([fomc], now_utc=rel + timedelta(minutes=25), calendar_updated_utc=rel)["active"] is True
    assert build_no_trade_zone([fomc], now_utc=rel + timedelta(minutes=31), calendar_updated_utc=rel)["active"] is False

    # CPI still active at +14 min (15m override), clears at +16 min
    assert build_no_trade_zone([cpi], now_utc=rel + timedelta(minutes=14), calendar_updated_utc=rel)["active"] is True
    assert build_no_trade_zone([cpi], now_utc=rel + timedelta(minutes=16), calendar_updated_utc=rel)["active"] is False


def test_groups_simultaneous_releases_and_forces_eia_low():
    rel = datetime(2026, 12, 23, 15, 30, tzinfo=timezone.utc)
    ev1 = _ev("EIA Crude Oil Inventories", rel, impact="Low")
    ev2 = _ev("US ISM Manufacturing PMI", rel, impact="High")

    z = build_no_trade_zone([ev1, ev2], now_utc=rel - timedelta(minutes=2), calendar_updated_utc=rel - timedelta(minutes=5))
    assert z["active"] is True
    assert len(z["events"]) == 2
    assert "EIA Crude Oil Inventories" in z["banner"]
    assert "US ISM Manufacturing PMI" in z["banner"]


def test_stale_or_empty_calendar_shows_warning():
    now = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    z_empty = build_no_trade_zone([], now_utc=now)
    assert z_empty["calendar_stale"] is True
    assert "unavailable" in z_empty["warning"].lower()

    ev = _ev("US CPI", now + timedelta(hours=2))
    z_old = build_no_trade_zone([ev], now_utc=now, calendar_updated_utc=now - timedelta(minutes=45))
    assert z_old["calendar_stale"] is True
    assert "unavailable" in z_old["warning"].lower()


def test_real_crude_oil_inventories_low_impact_fires_for_oil():
    rel = datetime(2026, 12, 30, 15, 30, tzinfo=timezone.utc)
    for title in ("Crude Oil Inventories", "API Weekly Crude Oil Stock", "OPEC+ JMMC Meeting"):
        ev = _ev(title, rel, impact="Low")
        z = build_no_trade_zone([ev], now_utc=rel - timedelta(minutes=3), calendar_updated_utc=rel - timedelta(minutes=5))
        assert z["active"] is True, title
        assert z["events"][0]["affected_assets"] == ["Oil"]


def test_raw_feed_low_eia_reaches_banner_not_scoring_list():
    from app.ingestion import economic_calendar as ec

    rel = datetime(2026, 12, 30, 15, 30, tzinfo=timezone.utc)
    raw = [{
        "title": "Crude Oil Inventories",
        "country": "USD",
        "date": rel.isoformat(),
        "impact": "Low",
    }]
    import json
    scoring_events = ec._parse_feed(json.dumps(raw))
    banner_events = ec.get_banner_oil_events()
    # Must NOT enter the scoring list, MUST reach banner list and fire NO-TRADE ZONE.
    assert scoring_events == []
    assert any(e.title == "Crude Oil Inventories" for e in banner_events)
    z = build_no_trade_zone(banner_events, now_utc=rel - timedelta(minutes=3), calendar_updated_utc=rel - timedelta(minutes=5))
    assert z["active"] is True
    assert z["events"][0]["affected_assets"] == ["Oil"]


def test_cold_start_cache_preload_shows_banner_and_cache_age():
    now = datetime(2026, 12, 23, 13, 27, tzinfo=timezone.utc)
    ev = _ev("US CPI y/y", now + timedelta(minutes=3), impact="High")
    z = build_no_trade_zone(
        [ev],
        now_utc=now,
        calendar_updated_utc=now - timedelta(minutes=12),
        from_cache=True,
    )
    assert z["active"] is True
    assert "Calendar from cache, updated 12m ago" == z["calendar_age_label"]
