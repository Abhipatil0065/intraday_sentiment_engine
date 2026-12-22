"""Tests for startup / sleep-wake catch-up planning and decay."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.analysis import sentiment_engine as se
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
)
from app.services.catchup import detect_sleep_wake, plan_catchup


@dataclass
class _Art:
    title: str
    published_at: datetime


def test_3_hour_gap_prioritizes_recent_and_records_line():
    now = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    articles = [
        _Art(f"Recent {i}", now - timedelta(minutes=15 * i)) for i in range(1, 6)
    ] + [
        _Art(f"Older {i}", now - timedelta(hours=5 + i)) for i in range(1, 4)
    ]
    t0 = time.monotonic()
    plan = plan_catchup(articles, now_utc=now, downtime_seconds=3 * 3600, llm_budget=4)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert plan["recent_count"] == 5
    assert plan["older_count"] == 3
    assert plan["recent_llm_count"] == 4
    assert plan["recent_heuristic_count"] == 1
    assert plan["older_llm_count"] == 0
    assert plan["older_heuristic_count"] == 3
    assert plan["history_gap_warning"] is False
    assert "offline 3h 0m" in plan["dashboard_line"]
    assert "8 articles processed" in plan["dashboard_line"]
    assert plan["llm_queue"][0].title == "Recent 1"
    assert elapsed_ms < 1000.0


def test_2_day_gap_triggers_history_warning_and_uses_spare_budget():
    now = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    articles = [
        _Art("Fresh 1", now - timedelta(minutes=20)),
        _Art("Old 1", now - timedelta(hours=10)),
        _Art("Old 2", now - timedelta(hours=14)),
    ]
    plan = plan_catchup(articles, now_utc=now, downtime_seconds=48 * 3600, llm_budget=2)

    assert plan["recent_llm_count"] == 1
    assert plan["older_llm_count"] == 1
    assert plan["older_heuristic_count"] == 1
    assert plan["history_gap_warning"] is True
    assert "warning: gap exceeds feed history" in plan["dashboard_line"]


def test_old_articles_do_not_count_as_fresh():
    now = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    fresh = se.WeightedSignal(
        asset=Asset.GOLD, title="Fresh CPI", direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.VERY_HIGH,
        published_at=now - timedelta(minutes=10), relevance=0.9, persistence=0.9,
        source_quality="TIER_1_OFFICIAL", category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL, cluster_id="f1",
    )
    old = se.WeightedSignal(
        asset=Asset.GOLD, title="Old CPI", direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.VERY_HIGH,
        published_at=now - timedelta(hours=6), relevance=0.9, persistence=0.9,
        source_quality="TIER_1_OFFICIAL", category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL, cluster_id="o1",
    )
    w_fresh = se._signal_weight(fresh, now)
    w_old = se._signal_weight(old, now)
    assert w_fresh > w_old


def test_wake_detection_ignores_slow_cycle():
    # Slow cycle: both wall and monotonic clocks advance by 600s.
    assert detect_sleep_wake(wall_delta_seconds=600.0, mono_delta_seconds=600.0) is False
    # True sleep/hibernate: wall jumps 3h while monotonic barely moves.
    assert detect_sleep_wake(wall_delta_seconds=10800.0, mono_delta_seconds=12.0) is True


def test_check_sleep_wake_end_to_end():
    from app.services import pipeline

    pipeline._last_tick_wall = None
    pipeline._last_tick_mono = None
    assert pipeline.check_sleep_wake(wall_now=1000.0, mono_now=100.0) is False
    # Slow 600s cycle: NOT a wake.
    assert pipeline.check_sleep_wake(wall_now=1600.0, mono_now=700.0) is False
    # Simulated 3h sleep: wall jumps 10800s while monotonic advances 5s.
    assert pipeline.check_sleep_wake(wall_now=12400.0, mono_now=705.0) is True
