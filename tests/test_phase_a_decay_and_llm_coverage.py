"""Phase A failing-first TDD tests:
1. Provisional 8h cutoff & gated event half-lives (actual releases / official
   decisions only; never commentary, previews or rumours).
2. Newer macro/policy/OPEC release supersedes older release in same series.
3. Pipeline duplicate + irrelevant pre-filter before LLM, overflow queue with
   provisional keyword result, and next-tick LLM replacement without double counting.
4. Dashboard/API LLM fallback percentage warning.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import delete, select

from app.analysis import sentiment_engine as se
from app.analysis.signal_factory import build_signal
from app.config import EVENT_HALF_LIFE_OVERRIDE, settings
from app.ingestion.base import RawArticle
from app.ingestion.news_fetcher import FetchReport
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
)
from tests.fixed_clock import FIXED_NOW as NOW, freeze_now

REPO = Path(__file__).resolve().parents[1]
INDEX_HTML = REPO / "app" / "dashboard" / "web" / "index.html"
DASHBOARD_PY = REPO / "app" / "dashboard" / "dashboard.py"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    freeze_now(monkeypatch)
    se.clear_bias_history()
    yield
    se.clear_bias_history()


# ---------------------------------------------------------------------------
# 1. Decay: 8h cutoff + gated event half-lives + superseding releases
# ---------------------------------------------------------------------------
def test_default_cutoff_is_8_hours_and_event_overrides_exist():
    assert settings.trading_day_cutoff_hours == 8.0
    for key in ("FOMC_DECISION", "CPI_PRINT", "HAWKISH_POLICY", "HOT_INFLATION", "OIL_SUPPLY_TIGHTNESS"):
        assert key in EVENT_HALF_LIFE_OVERRIDE
        assert EVENT_HALF_LIFE_OVERRIDE[key] >= 3.0


def test_actual_cpi_and_official_fomc_stay_directional_at_4h():
    cpi = build_signal(
        asset=Asset.GOLD,
        title="US CPI comes in hotter than expected at 3.8%",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(hours=4),
        relevance=0.82,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="cpi-1",
    )
    r_cpi = se.compute([cpi], Asset.GOLD, now=NOW)
    assert cpi.final_weight >= se.MIN_TOTAL_WEIGHT
    assert r_cpi.bias is se.Bias.BEARISH

    fomc = build_signal(
        asset=Asset.GOLD,
        title="FOMC hikes rates 25bp, signals higher for longer",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(hours=4),
        relevance=0.90,
        persistence=0.90,
        category=NewsCategory.CENTRAL_BANK,
        report_kind=ReportKind.GENERAL,
        cluster_id="fomc-1",
    )
    r_fomc = se.compute([fomc], Asset.GOLD, now=NOW)
    assert fomc.final_weight >= se.MIN_TOTAL_WEIGHT
    assert r_fomc.bias is se.Bias.BEARISH


def test_longer_half_lives_exclude_rumours_previews_and_commentary():
    # Identical base params except headline/report_kind framing -> must NOT get 4h override
    kwargs = dict(
        asset=Asset.GOLD,
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(hours=4),
        relevance=0.90,
        persistence=0.90,
        category=NewsCategory.CENTRAL_BANK,
    )
    rumour = build_signal(
        title="Sources say FOMC may hike 25bp next week",
        report_kind=ReportKind.GENERAL,
        cluster_id="r1",
        **kwargs,
    )
    preview = build_signal(
        title="FOMC preview: Fed expected to hike 25bp",
        report_kind=ReportKind.PREP,
        cluster_id="p1",
        **kwargs,
    )
    commentary = build_signal(
        title="Fed's Waller says inflation warrants tighter policy",
        report_kind=ReportKind.GENERAL,
        cluster_id="c1",
        **kwargs,
    )
    for sig in (rumour, preview, commentary):
        w = se._signal_weight(sig, NOW)
        # 1.5h tier half-life at 4h gives decay = 0.5**(4/1.5) = 0.1575 (vs 0.500 for 4.0h override)
        assert w < 0.20, f"{sig.title!r} unexpectedly received longer half-life override: w={w}"


def test_newer_release_supersedes_older_release_same_series():
    older_cpi = build_signal(
        asset=Asset.GOLD,
        title="US CPI comes in cooler than expected at 2.5% vs 2.8% forecast",
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(hours=3),
        relevance=0.85,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="cpi-old",
    )
    newer_cpi = build_signal(
        asset=Asset.GOLD,
        title="US CPI comes in hotter than expected at 3.3% vs 2.8% forecast",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=15),
        relevance=0.85,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="cpi-new",
    )
    res = se.compute([older_cpi, newer_cpi], Asset.GOLD, now=NOW)
    assert older_cpi.final_weight == 0.0
    assert newer_cpi.final_weight > 0.0
    assert res.bull_weight == 0.0
    assert res.bear_weight > 0.0
    assert res.bias is se.Bias.BEARISH
    assert res.contributing_articles == 1


def test_different_release_series_do_not_supersede_each_other():
    cpi = build_signal(
        asset=Asset.GOLD,
        title="US CPI comes in hotter than expected at 3.3% vs 2.8% forecast",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(hours=2),
        relevance=0.85,
        persistence=0.85,
        category=NewsCategory.INFLATION,
        report_kind=ReportKind.ACTUAL,
        cluster_id="cpi-1",
    )
    nfp = build_signal(
        asset=Asset.GOLD,
        title="US Nonfarm Payrolls miss forecast at 90K vs 180K expected",
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=15),
        relevance=0.85,
        persistence=0.85,
        category=NewsCategory.EMPLOYMENT,
        report_kind=ReportKind.ACTUAL,
        cluster_id="nfp-1",
    )
    res = se.compute([cpi, nfp], Asset.GOLD, now=NOW)
    assert cpi.final_weight > 0.0 and nfp.final_weight > 0.0
    assert res.contributing_articles == 2


# ---------------------------------------------------------------------------
# 2. LLM pre-filter + overflow queue + provisional replacement (no double count)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_pipeline_prefilters_and_queues_overflow_then_replaces_cleanly(monkeypatch):
    from app.analysis.news_classifier import ArticleAnalysis, AssetAnalysis
    from app.database import init_db, session_scope
    from app.models.db_models import (
        Alert,
        ArticleEvent,
        AssetImpact,
        DroppedArticle,
        NewsArticle,
        NewsEvent,
        PipelineRun,
        SentimentSnapshot,
    )
    from app.models.enums import Verification
    from app.services import pipeline as pl

    init_db()
    pl._dedup.clear() if hasattr(pl._dedup, "clear") else None
    with session_scope() as session:
        for model in (Alert, AssetImpact, ArticleEvent, NewsArticle, NewsEvent, DroppedArticle, SentimentSnapshot, PipelineRun):
            session.execute(delete(model))

    llm_titles: list[str] = []

    class FakeClient:
        @staticmethod
        def circuit_breaker():
            class CB:
                is_open = False
            return CB()

        @staticmethod
        async def reset_circuit_breaker():
            pass

        @staticmethod
        def llm_status():
            return "ok"

        @staticmethod
        def requests_in_window():
            return len(llm_titles)

    async def fake_analyze(title: str, body: str = ""):
        llm_titles.append(title)
        an = ArticleAnalysis(
            category=NewsCategory.CENTRAL_BANK,
            importance=EconomicImportance.VERY_HIGH,
            report_kind=ReportKind.GENERAL,
            verification=Verification.CONFIRMED,
            relevance_score=0.95,
            assets=[
                AssetAnalysis(
                    asset=Asset.GOLD,
                    direction=Direction.BEARISH,
                    strength=ImpactStrength.VERY_HIGH,
                    relevance=0.95,
                    persistence=0.85,
                    reason="LLM hawkish override",
                    transmission="Higher rates -> bearish gold",
                )
            ],
            event_summary=title[:200],
            mode="llm",
            note="Classified by fake LLM.",
        )
        return an, True, "ok"

    # Batch has:
    # 1) Irrelevant sports story (must NOT burn LLM slot)
    # 2) Two duplicate headlines of same Fed hike story (only 1st uses LLM slot!)
    # 3) Overflow relevant headline ("ECB raises rates...") -> queued on tick 1 with provisional keyword impacts
    batch = [
        RawArticle(guid="g-sport", source="Local Gazette", source_quality="TIER_4_OTHER",
                   url="https://ex.com/s", title="Local bakery opens new downtown shop on Tuesday",
                   body="", published_raw="2026-10-04T14:25:00Z"),
        RawArticle(guid="g-fed-1", source="Reuters", source_quality="TIER_1_OFFICIAL",
                   url="https://ex.com/f1", title="Federal Reserve hikes rates by 25bp",
                   body="", published_raw="2026-10-04T14:24:00Z"),
        RawArticle(guid="g-fed-2", source="Investing", source_quality="TIER_2_MAJOR",
                   url="https://ex.com/f2", title="Federal Reserve hikes rates by 25bp",
                   body="", published_raw="2026-10-04T14:23:00Z"),
        RawArticle(guid="g-ecb-1", source="Reuters", source_quality="TIER_2_MAJOR",
                   url="https://ex.com/e1", title="ECB signals surprise rate hike as eurozone inflation accelerates",
                   body="", published_raw="2026-10-04T14:20:00Z"),
    ]

    async def fake_fetch_all():
        return FetchReport(articles=batch, errors=[], sources_polled=1, sources_ok=1)

    async def fake_fetch_cal():
        return [], []

    monkeypatch.setattr(pl, "LLM_BATCH_LIMIT", 1)
    monkeypatch.setattr(settings, "drop_low_impact_articles", True, raising=False)
    monkeypatch.setattr(settings, "only_llm_verdict_may_drop", True, raising=False)
    with patch("app.services.pipeline.llm_client", FakeClient), \
         patch("app.services.pipeline.analyze_article", side_effect=fake_analyze), \
         patch("app.services.pipeline.fetch_all_news", fake_fetch_all), \
         patch("app.services.pipeline.fetch_calendar", fake_fetch_cal), \
         patch.object(type(settings), "has_llm", property(lambda self: True)):
        stats1 = await pl.run_once()

        # Irrelevant & duplicate skipped LLM -> ONLY the 1st Fed article consumed the 1-slot cap!
        assert llm_titles == ["Federal Reserve hikes rates by 25bp"]
        assert stats1.llm_new_skipped_prefilter == 2
        assert stats1.llm_new_skipped_batch == 1

        with session_scope() as s:
            ecb1 = s.scalar(select(NewsArticle).where(NewsArticle.guid == "g-ecb-1"))
            assert ecb1 is not None and ecb1.analysis_mode == "heuristic"
            imp1 = s.scalars(select(AssetImpact).where(AssetImpact.article_id == ecb1.id)).all()
            assert len(imp1) > 0, "Overflow article must keep provisional keyword impacts meanwhile"
            cnt_articles_t1 = len(s.scalars(select(NewsArticle)).all())

        # Tick 2: no new articles; queued ECB article is upgraded by LLM without duplicating article/event/impacts
        batch.clear()
        stats2 = await pl.run_once()
        assert "ECB signals surprise rate hike as eurozone inflation accelerates" in llm_titles
        assert stats2.llm_queue_upgraded == 1

        with session_scope() as s:
            ecb2 = s.scalar(select(NewsArticle).where(NewsArticle.guid == "g-ecb-1"))
            assert ecb2 is not None and ecb2.analysis_mode == "llm" and ecb2.llm_used is True
            imp2 = s.scalars(select(AssetImpact).where(AssetImpact.article_id == ecb2.id)).all()
            assert len(imp2) == 1 and imp2[0].reason == "LLM hawkish override"
            assert len(s.scalars(select(NewsArticle)).all()) == cnt_articles_t1


# ---------------------------------------------------------------------------
# 3. Dashboard warning shows LLM fallback percentage
# ---------------------------------------------------------------------------
def test_api_and_dashboard_expose_llm_fallback_percentage(monkeypatch, tmp_path):
    from app.database import init_db, session_scope
    from app.main import build_payload
    from app.models.db_models import NewsArticle
    from app.services import pipeline as pl

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'fb.db'}")
    init_db()
    with session_scope() as session:
        for i in range(4):
            session.add(NewsArticle(
                guid=f"fb-{i}",
                source="Reuters",
                title=f"Headline {i}",
                body="",
                url=f"https://example.com/{i}",
                published_at_utc=NOW,
                is_today=True,
                analysis_mode="heuristic" if i == 0 else "llm",
                analysis_note="LLM timed out (>30s); heuristic fallback used." if i == 0 else "llm",
                llm_used=(i != 0),
            ))
        session.flush()
        with patch.object(type(settings), "has_llm", property(lambda self: True)):
            payload = build_payload(session)
            st = payload["status"]
            assert st["llm_fallback_count"] == 1
            assert st["llm_total_articles"] == 4
            assert st["llm_fallback_pct"] == 25.0

    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "llm_fallback_pct" in html
    assert "Fallback" in html
    assert "llm_fallback_pct" in DASHBOARD_PY.read_text(encoding="utf-8")
