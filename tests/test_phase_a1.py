"""Phase A.1 failing-first TDD tests:
1. Event tiers restored: TIER_MULTIPLIERS = 1.0/0.65/0.35, TIER_HALF_LIVES = 3h/1.5h/0.5h.
2. Source tiers (QUALITY_MULT) unchanged.
3. Repeated copies of one rumour count as ONE story (both direct compute() and clustering).
4. Release superseding requires same series AND same country (UK CPI must not replace US CPI).
5. LLM queue processes fresh high-impact news first and expires stale items.
6. EQUITY geopolitical double-discount verified without raising EQUITY_RELEVANCE.
"""
from __future__ import annotations

from datetime import timedelta
from unittest.mock import patch

import pytest
from sqlalchemy import select

from app.analysis import event_clustering as ec
from app.analysis import sentiment_engine as se
from app.analysis.signal_factory import build_signal
from app.analysis.transmission_map import EventType, transmission
from app.config import EQUITY_RELEVANCE, TIER_HALF_LIVES, TIER_MULTIPLIERS, settings
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
    Verification,
)
from tests.fixed_clock import FIXED_NOW as NOW, freeze_now


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    freeze_now(monkeypatch)
    se.clear_bias_history()
    yield
    se.clear_bias_history()


# ---------------------------------------------------------------------------
# 1. Provisional event tiers & half-lives + unchanged source tiers
# ---------------------------------------------------------------------------
def test_provisional_event_tiers_and_half_lives_with_unchanged_source_tiers():
    assert TIER_MULTIPLIERS == {"TIER_1": 1.00, "TIER_2": 0.65, "TIER_3": 0.35}
    assert TIER_HALF_LIVES == {"TIER_1": 3.0, "TIER_2": 1.5, "TIER_3": 0.5}
    assert se.QUALITY_MULT == {
        "TIER_1_OFFICIAL": 1.00,
        "TIER_2_MAJOR": 0.97,
        "TIER_3_CRYPTO": 0.94,
        "TIER_4_OTHER": 0.90,
    }


def test_repeated_rumour_copies_count_as_one_story():
    # Ten fresh copies of ONE rumour (both with and without cluster_id) vs ONE counter signal
    rumours_same_cluster = [
        build_signal(
            asset=Asset.GOLD,
            title="Sources say Fed may pause hikes soon",
            direction=Direction.BULLISH,
            strength=ImpactStrength.HIGH,
            importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=5),
            relevance=0.80,
            persistence=0.70,
            category=NewsCategory.CENTRAL_BANK,
            report_kind=ReportKind.GENERAL,
            cluster_id="rumour-x",
        )
        for _ in range(10)
    ]
    rumours_no_cluster = [
        build_signal(
            asset=Asset.GOLD,
            title="Sources say Fed may pause hikes soon",
            direction=Direction.BULLISH,
            strength=ImpactStrength.HIGH,
            importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=5 + i),
            relevance=0.80,
            persistence=0.70,
            source_quality="TIER_2_MAJOR" if i % 2 == 0 else "TIER_4_OTHER",
            category=NewsCategory.CENTRAL_BANK,
            report_kind=ReportKind.GENERAL,
            cluster_id="",
        )
        for i in range(10)
    ]

    single = [rumours_same_cluster[0]]
    r_single = se.compute(single, Asset.GOLD, now=NOW)
    se.clear_bias_history()
    r_ten_cluster = se.compute(rumours_same_cluster, Asset.GOLD, now=NOW)
    se.clear_bias_history()
    r_ten_nocluster = se.compute(rumours_no_cluster, Asset.GOLD, now=NOW)

    # Ten repeated copies must carry the exact same bullish weight as ONE copy (1 story)
    assert r_ten_cluster.bull_weight == pytest.approx(r_single.bull_weight, rel=1e-4)
    assert r_ten_cluster.contributing_articles == 1
    assert r_ten_nocluster.bull_weight == pytest.approx(r_single.bull_weight, rel=1e-4)
    assert r_ten_nocluster.contributing_articles == 1

    # Also through event_clustering: repeated copies of an unverified rumour get no corroboration boost
    clustered = ec.cluster_signals(rumours_no_cluster)
    assert len(clustered) == 1
    assert clustered[0].corroboration == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Country-scoped release superseding (UK CPI must NOT replace US CPI)
# ---------------------------------------------------------------------------
def test_uk_cpi_does_not_supersede_us_cpi_but_us_cpi_does():
    us_cpi = build_signal(
        asset=Asset.GOLD,
        title="US CPI rises 3.4% YoY vs 3.1% forecast",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(hours=2),
        relevance=0.90,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="us-cpi",
    )
    uk_cpi = build_signal(
        asset=Asset.GOLD,
        title="British CPI eases to 2.0% YoY vs 2.2% forecast",
        direction=Direction.BULLISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=20),
        relevance=0.70,
        persistence=0.75,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="uk-cpi",
    )
    de_cpi = build_signal(
        asset=Asset.GOLD,
        title="German CPI holds steady at 2.3% YoY",
        direction=Direction.BULLISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=10),
        relevance=0.60,
        persistence=0.70,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="de-cpi",
    )

    assert se._release_series_key(us_cpi) == "SERIES:CPI:US"
    assert se._release_series_key(uk_cpi) == "SERIES:CPI:UK"
    assert se._release_series_key(de_cpi) == "SERIES:CPI:DE"

    superseded = se._superseded_signal_ids([us_cpi, uk_cpi, de_cpi])
    assert id(us_cpi) not in superseded
    assert id(uk_cpi) not in superseded

    se.compute([us_cpi, uk_cpi, de_cpi], Asset.GOLD, now=NOW)
    assert us_cpi.final_weight > 0.0
    assert uk_cpi.final_weight > 0.0

    # A newer U.S. CPI release DOES supersede the older US CPI while leaving UK CPI untouched
    us_cpi_revised = build_signal(
        asset=Asset.GOLD,
        title="U.S. Core CPI revised higher to 3.5% YoY",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.90,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="us-cpi-rev",
    )
    superseded2 = se._superseded_signal_ids([us_cpi, uk_cpi, us_cpi_revised])
    assert id(us_cpi) in superseded2
    assert id(uk_cpi) not in superseded2
    assert id(us_cpi_revised) not in superseded2


# ---------------------------------------------------------------------------
# 3. Overflow queue: fresh high-impact first + expire stale queued items
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_llm_queue_prioritizes_fresh_high_impact_and_expires_stale(monkeypatch, tmp_path):
    from app.analysis.news_classifier import ArticleAnalysis, AssetAnalysis
    from app.database import init_db, session_scope
    from app.models.db_models import NewsArticle
    from app.services import pipeline as pl

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'q.db'}")
    init_db()
    pl._dedup = pl.EventDeduplicator()
    pl._dedup_seeded = False

    processed_titles: list[str] = []

    class FakeClient:
        @staticmethod
        def circuit_breaker():
            class _CB:
                is_open = False
            return _CB()

        @staticmethod
        def llm_status():
            return "ok"

        @staticmethod
        def requests_in_window():
            return len(processed_titles)

    async def fake_analyze(title: str, body: str = ""):
        processed_titles.append(title)
        an = ArticleAnalysis(
            category=NewsCategory.CENTRAL_BANK,
            importance=EconomicImportance.VERY_HIGH,
            report_kind=ReportKind.ACTUAL,
            verification=Verification.CONFIRMED,
            relevance_score=0.95,
            assets=[
                AssetAnalysis(
                    asset=Asset.GOLD,
                    direction=Direction.BEARISH,
                    strength=ImpactStrength.VERY_HIGH,
                    relevance=0.95,
                    persistence=0.85,
                    reason="LLM verdict",
                    transmission="Higher rates",
                )
            ],
            event_summary=title[:200],
            mode="llm",
            note="Classified by fake LLM.",
        )
        return an, True, "ok"

    # Seed 3 queued articles:
    # 1) Stale (> 120m): must EXPIRE without calling LLM
    # 2) Fresh MEDIUM TIER_4: lower priority than #3
    # 3) Fresh VERY_HIGH TIER_1 (older by 2m than #2, but much higher impact!): must run FIRST
    with session_scope() as s:
        s.add_all([
            NewsArticle(
                guid="q-stale",
                source="Reuters",
                source_quality="TIER_1_OFFICIAL",
                url="https://ex.com/stale",
                title="Stale queued headline from 3 hours ago",
                body="",
                published_at_utc=(NOW - timedelta(hours=3)).replace(tzinfo=None),
                is_today=True,
                category="Central Bank",
                importance="HIGH",
                report_kind="GENERAL",
                verification="CONFIRMED",
                relevance_score=0.8,
                analysis_mode="heuristic",
                analysis_note="LLM batch cap reached; heuristic provisional (queued for LLM).",
                llm_used=False,
            ),
            NewsArticle(
                guid="q-low-newer",
                source="Blog",
                source_quality="TIER_4_OTHER",
                url="https://ex.com/low",
                title="Minor market chatter on dollar",
                body="",
                published_at_utc=(NOW - timedelta(minutes=3)).replace(tzinfo=None),
                is_today=True,
                category="USD / DXY",
                importance="MEDIUM",
                report_kind="GENERAL",
                verification="CONFIRMED",
                relevance_score=0.4,
                analysis_mode="heuristic",
                analysis_note="LLM batch cap reached; heuristic provisional (queued for LLM).",
                llm_used=False,
            ),
            NewsArticle(
                guid="q-high-tier1",
                source="BLS Releases",
                source_quality="TIER_1_OFFICIAL",
                url="https://ex.com/cpi",
                title="US CPI comes in at 3.8% vs 3.3% forecast",
                body="",
                published_at_utc=(NOW - timedelta(minutes=5)).replace(tzinfo=None),
                is_today=True,
                category="Inflation",
                importance="VERY_HIGH",
                report_kind="ACTUAL_DATA",
                verification="CONFIRMED",
                relevance_score=0.95,
                analysis_mode="heuristic",
                analysis_note="LLM batch cap reached; heuristic provisional (queued for LLM).",
                llm_used=False,
            ),
        ])

    stats = pl.IngestStats()
    with patch("app.services.pipeline.llm_client", FakeClient), \
         patch("app.services.pipeline.analyze_article", side_effect=fake_analyze), \
         patch.object(type(settings), "has_llm", property(lambda self: True)):
        with session_scope() as s:
            upgraded = await pl._process_llm_overflow_queue(s, stats, budget=1)
            assert upgraded == 1
            assert stats.llm_queue_expired == 1
            assert processed_titles == ["US CPI comes in at 3.8% vs 3.3% forecast"]

            stale_row = s.scalar(select(NewsArticle).where(NewsArticle.guid == "q-stale"))
            assert "expired" in (stale_row.analysis_note or "").lower()
            assert "queued for llm" not in (stale_row.analysis_note or "").lower()

            fb = pl.compute_llm_fallback_metrics(s)
            # Only q-low-newer remains actively queued; q-cpi was upgraded and q-stale expired
            assert fb["queued"] == 1


# ---------------------------------------------------------------------------
# 4. EQUITY geopolitical double-discount check (EQUITY_RELEVANCE stays 0.50)
# ---------------------------------------------------------------------------
def test_equity_geopolitics_relevance_untouched_and_double_discounted():
    assert EQUITY_RELEVANCE[NewsCategory.GEOPOLITICS] == 0.50
    entry = transmission(EventType.GEOPOLITICAL_RISK, Asset.EQUITY)
    assert entry.sign == -1
    assert entry.magnitude == 0.30

    sig = build_signal(
        asset=Asset.EQUITY,
        title="US launches military strikes on Iran targets",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=EQUITY_RELEVANCE[NewsCategory.GEOPOLITICS],
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    w = se._signal_weight(sig, NOW)
    # Double discount: relevance (0.50) * asset_sensitivity (0.30) = 0.15x before decay/persistence
    assert w < se.MIN_TOTAL_WEIGHT
