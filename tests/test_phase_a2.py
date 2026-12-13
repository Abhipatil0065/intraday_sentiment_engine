"""Phase A.2 failing-first TDD tests:
1. Temporary DB copy guard refuses live database in test/simulation mode.
2. Fresh confirmed high-impact TIER_1 or TIER_2 story gives direction;
   lone rumour or commentary stays NEUTRAL.
3. Headline CPI, Core CPI, MoM and YoY are NOT dropped before scoring,
   while one release still counts as one vote (headline+core separate, MoM+YoY collapsed to 1).
4. Geopolitics applies ONLY one equity discount (EQUITY_RELEVANCE=0.50 once, not 0.50 * 0.30).
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from app import database as db
from app.analysis import sentiment_engine as se
from app.analysis.sentiment_engine import Bias
from app.analysis.equity_card import build_equity_card
from app.analysis.event_deduplication import EventDeduplicator
from app.analysis.signal_factory import build_signal
from app.config import EQUITY_RELEVANCE, TIER_MULTIPLIERS
from app.ingestion.base import RawArticle
from app.market.session_detector import SessionName
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
)
from app.services.pipeline import _prefilter_skip_reason
from tests.fixed_clock import FIXED_NOW as NOW, freeze_now


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    freeze_now(monkeypatch)
    se.clear_bias_history()
    yield
    se.clear_bias_history()


# ---------------------------------------------------------------------------
# 1. Guard enforcing temporary database copy in test/simulation mode
# ---------------------------------------------------------------------------
def test_live_database_guard_blocks_sim_and_temporary_copy_isolates(tmp_path, monkeypatch):
    live_url = f"sqlite:///{db._LIVE_DB_PATH.as_posix()}"
    monkeypatch.setenv("SIMULATION_MODE", "1")
    with pytest.raises(RuntimeError, match="live database"):
        db.assert_not_live_db(live_url)

    # Create a tiny stand-in source DB and verify temporary_db_copy uses an isolated copy
    src = tmp_path / "source.db"
    orig_engine = db.engine
    with db.temporary_db_copy(None) as temp_path:
        assert temp_path != db._LIVE_DB_PATH
        assert db._LIVE_DB_PATH.as_posix() not in str(db.engine.url)
    # Restored back cleanly
    assert db.engine is orig_engine


# ---------------------------------------------------------------------------
# 2. Signal floor vs tier weights: T1/T2 directional vs lone rumour/commentary NEUTRAL
# ---------------------------------------------------------------------------
def test_fresh_confirmed_tier1_and_tier2_directional_while_lone_rumour_commentary_neutral():
    t1 = build_signal(
        asset=Asset.GOLD,
        title="US CPI rises 3.8% YoY vs 3.4% forecast",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.90,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
    )
    t2_fed = build_signal(
        asset=Asset.GOLD,
        title="Fed holds benchmark rate steady",
        direction=Direction.BEARISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.80,
        persistence=0.70,
        category=NewsCategory.CENTRAL_BANK,
        report_kind=ReportKind.GENERAL,
    )
    lone_rumour = build_signal(
        asset=Asset.GOLD,
        title="Sources say Fed may cut rates soon",
        direction=Direction.BULLISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.90,
        persistence=0.80,
        category=NewsCategory.CENTRAL_BANK,
        report_kind=ReportKind.GENERAL,
    )
    lone_commentary = build_signal(
        asset=Asset.GOLD,
        title="Commentary: Fed keeps rates restrictive",
        direction=Direction.BEARISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.95,
        persistence=0.85,
        category=NewsCategory.CENTRAL_BANK,
        report_kind=ReportKind.GENERAL,
    )

    assert se.event_tier(t1) == "TIER_1"
    assert se.event_tier(t2_fed) == "TIER_2"
    assert se.event_tier(lone_rumour) == "TIER_3"
    assert se.event_tier(lone_commentary) == "TIER_3"

    assert se.compute([t1], Asset.GOLD, now=NOW).bias is Bias.BEARISH
    se.clear_bias_history()
    assert se.compute([t2_fed], Asset.GOLD, now=NOW).bias is Bias.BEARISH
    se.clear_bias_history()
    assert se.compute([lone_rumour], Asset.GOLD, now=NOW).bias is Bias.NEUTRAL
    se.clear_bias_history()
    assert se.compute([lone_commentary], Asset.GOLD, now=NOW).bias is Bias.NEUTRAL


# ---------------------------------------------------------------------------
# 3. CPI / Core CPI / MoM / YoY not dropped before scoring; 1 release = 1 vote
# ---------------------------------------------------------------------------
def test_cpi_core_mom_yoy_survive_prefilter_and_one_release_not_double_counted():
    dedup = EventDeduplicator()
    headlines = [
        "US CPI YoY Actual 3.7% (Forecast 3.7%, Previous -)",
        "US Core CPI YoY Actual 2.9% (Forecast 2.9%, Previous -)",
        "US CPI MoM Actual -0.1% (Forecast -0.1%, Previous 0.4%)",
        "US Core CPI MoM Actual 0.2% (Forecast 0.2%, Previous 0.3%)",
    ]
    results = [dedup.match(h, NOW, now=NOW) for h in headlines]
    assert all(r.is_new_event for r in results), f"Merged at ingest: {results}"
    assert len({r.event_key for r in results}) == 4

    for idx, h in enumerate(headlines):
        art = RawArticle(
            guid=f"cpi-{idx}",
            source="Financial Juice",
            source_quality="TIER_2_MAJOR",
            url=f"https://ex.com/{idx}",
            title=h,
            body="",
            published_raw=NOW.isoformat(),
        )
        assert _prefilter_skip_reason(art, results[idx], is_fj=False) is None

    # Exact duplicate of Core CPI YoY from another wire MUST still collapse at ingest
    dup_res = dedup.match("US Core CPI YoY Actual 2.9% (Forecast 2.9%, Previous 3.0%)", NOW, now=NOW)
    assert dup_res.is_new_event is False

    # At scoring: US CPI YoY + US CPI MoM collapse to ONE Headline vote (not 2 votes),
    # while US Core CPI YoY + US Core CPI MoM collapse to ONE Core vote -> 2 contributing stories total!
    sigs = [
        build_signal(
            asset=Asset.GOLD, title=headlines[0], direction=Direction.BEARISH,
            strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.VERY_HIGH,
            published_at=NOW - timedelta(minutes=2), relevance=0.90, persistence=0.85,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL,
            event_key=results[0].event_key, cluster_id=results[0].event_key,
        ),
        build_signal(
            asset=Asset.GOLD, title=headlines[2], direction=Direction.BEARISH,
            strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.VERY_HIGH,
            published_at=NOW - timedelta(minutes=2), relevance=0.90, persistence=0.85,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL,
            event_key=results[2].event_key, cluster_id=results[2].event_key,
        ),
        build_signal(
            asset=Asset.GOLD, title=headlines[1], direction=Direction.BEARISH,
            strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.VERY_HIGH,
            published_at=NOW - timedelta(minutes=2), relevance=0.90, persistence=0.85,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL,
            event_key=results[1].event_key, cluster_id=results[1].event_key,
        ),
        build_signal(
            asset=Asset.GOLD, title=headlines[3], direction=Direction.BEARISH,
            strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.VERY_HIGH,
            published_at=NOW - timedelta(minutes=2), relevance=0.90, persistence=0.85,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL,
            event_key=results[3].event_key, cluster_id=results[3].event_key,
        ),
    ]
    res = se.compute(sigs, Asset.GOLD, now=NOW)
    # 1 vote for Headline CPI + 1 vote for Core CPI = 2 (NOT 4!)
    assert res.contributing_articles == 2


# ---------------------------------------------------------------------------
# 4. Single equity discount for geopolitics (not discounted twice)
# ---------------------------------------------------------------------------
def test_equity_geopolitics_discounted_once_not_twice():
    assert EQUITY_RELEVANCE[NewsCategory.GEOPOLITICS] == 0.50

    sig_geo = build_signal(
        asset=Asset.BITCOIN,
        title="S&P 500 drops as US launches military strikes on Iranian oil infrastructure",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    card = build_equity_card([sig_geo], now=NOW, session=SessionName.US)
    assert card.bias == Bias.BEARISH.value
    # Single discount of 0.50 keeps weight well above 0.25 (vs double-discount 0.14)
    assert card.drivers[0]["weight"] > 0.25
    assert card.drivers[0]["weight"] < 0.60
