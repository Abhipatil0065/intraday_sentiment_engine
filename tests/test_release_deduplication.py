"""Failing-first tests for duplicate detection of headlines with release figures."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.analysis import news_classifier as nc
from app.analysis import sentiment_engine as se
from app.analysis.event_clustering import (
    cluster_signals,
    is_correction_or_retraction,
    supersede_corrected_signals,
)
from app.analysis.event_deduplication import EventDeduplicator, normalise_tokens
from app.analysis.signal_factory import build_signal
from app.ingestion.base import RawArticle
from app.models.db_models import Base, NewsArticle, NewsEvent
from app.models.enums import Asset, Direction, EconomicImportance, ImpactStrength, NewsCategory, ReportKind
from app.services import pipeline

NOW = datetime(2026, 12, 14, 16, 15, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# 1. Same release reported twice with same figures -> count once
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "first_title,second_title",
    [
        (
            "EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)",
            "Reuters: EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M, Previous 0.5M)",
        ),
        (
            "US CPI y/y Actual 3.2% (Forecast 3.0%)",
            "US annual CPI rises 3.2% vs 3.0% expected",
        ),
        (
            "US Nonfarm Payrolls Actual 250K (Forecast 200K)",
            "US nonfarm payrolls rise 250K vs 200K expected",
        ),
    ],
)
def test_same_release_same_figures_merges_and_counts_once(first_title: str, second_title: str):
    d = EventDeduplicator()
    first = d.match(first_title, NOW, now=NOW)
    second = d.match(second_title, NOW + timedelta(minutes=2), now=NOW + timedelta(minutes=2))
    assert first.is_new_event is True
    assert second.is_new_event is False
    assert second.event_key == first.event_key


# ---------------------------------------------------------------------------
# 2. Different actual figures -> separate releases (even at exact same timestamp)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "first_title,second_title",
    [
        (
            "EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)",
            "EIA Crude Oil Inventories Actual 6.1M (Forecast 1.5M)",
        ),
        (
            "US CPI Actual 0.5% (Forecast 0.3%)",
            "US CPI Actual 0.2% (Forecast 0.3%)",
        ),
        (
            "Japanese Tankan Big Mfg Index Actual 27 (Forecast 26, Previous 24)",
            "Japanese Tankan Big Mfg Index Actual 22 (Forecast 25, Previous 24)",
        ),
        (
            "US Retail Sales Actual 0.8% (Forecast 0.3%)",
            "US Retail Sales Actual -0.4% (Forecast 0.3%)",
        ),
    ],
)
def test_different_actual_figures_stay_separate(first_title: str, second_title: str):
    d = EventDeduplicator()
    first = d.match(first_title, NOW, now=NOW)
    second = d.match(second_title, NOW, now=NOW)
    assert first.is_new_event is True
    assert second.is_new_event is True
    assert second.event_key != first.event_key


# ---------------------------------------------------------------------------
# 3. Different periods, cadences, or subseries -> separate releases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "first_title,second_title",
    [
        ("US Q3 GDP Actual 2.8% (Forecast 2.8%)", "US Q4 GDP Actual 2.1% (Forecast 2.0%)"),
        ("US Retail Sales October Actual 0.5%", "US Retail Sales November Actual 0.5%"),
        ("US Retail Sales MoM Actual 0.5%", "US Retail Sales YoY Actual 3.1%"),
        (
            "Japanese Tankan Big Mfg Index Actual 27 (Forecast 26, Previous 24)",
            "Japanese Tankan Big Non-Mfg Index Actual 36 (Forecast 35, Previous 35)",
        ),
    ],
)
def test_different_periods_or_subseries_stay_separate(first_title: str, second_title: str):
    d = EventDeduplicator()
    first = d.match(first_title, NOW, now=NOW)
    second = d.match(second_title, NOW + timedelta(minutes=1), now=NOW + timedelta(minutes=1))
    assert first.is_new_event is True
    assert second.is_new_event is True
    assert second.event_key != first.event_key


# ---------------------------------------------------------------------------
# 4. Different countries -> separate releases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "first_title,second_title",
    [
        ("UK Manufacturing PMI Actual 51.2 (Forecast 50.0)", "German Manufacturing PMI Actual 46.8 (Forecast 47.0)"),
        ("UK Retail Sales Actual 0.5% (Forecast 0.2%)", "US Retail Sales Actual -0.3% (Forecast 0.1%)"),
        ("Australian CPI Actual 3.4% (Forecast 3.2%)", "Canadian CPI Actual 2.1% (Forecast 2.3%)"),
        ("US CPI Actual 3.2% (Forecast 3.0%)", "UK CPI Actual 3.2% (Forecast 3.0%)"),
    ],
)
def test_different_countries_stay_separate(first_title: str, second_title: str):
    d = EventDeduplicator()
    first = d.match(first_title, NOW, now=NOW)
    second = d.match(second_title, NOW + timedelta(minutes=1), now=NOW + timedelta(minutes=1))
    assert first.is_new_event is True
    assert second.is_new_event is True
    assert second.event_key != first.event_key


# ---------------------------------------------------------------------------
# 5. Revised or corrected figure replaces old one (never counts both)
# ---------------------------------------------------------------------------
def test_revised_or_corrected_release_replaces_old_figure_and_not_skipped():
    orig_title = "EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)"
    rev_title = "REVISED: EIA Crude Oil Inventories Actual 2.4M (Forecast -1.2M)"

    assert is_correction_or_retraction(rev_title) is True

    d = EventDeduplicator()
    orig_dd = d.match(orig_title, NOW - timedelta(minutes=15), now=NOW)
    rev_dd = d.match(rev_title, NOW, now=NOW)
    assert rev_dd.event_key != orig_dd.event_key
    assert pipeline._prefilter_skip_reason(
        RawArticle(guid="rev-1", source="Reuters", source_quality="TIER_2_MAJOR", url="https://x/1", title=rev_title),
        rev_dd,
        is_fj=False,
    ) is None

    s_orig = build_signal(
        asset=Asset.OIL, title=orig_title, direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=15), relevance=1.0, persistence=0.7,
        category=NewsCategory.OIL_ENERGY, report_kind=ReportKind.ACTUAL,
        event_key=orig_dd.event_key,
    )
    s_rev = build_signal(
        asset=Asset.OIL, title=rev_title, direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH, importance=EconomicImportance.HIGH,
        published_at=NOW, relevance=1.0, persistence=0.7,
        category=NewsCategory.OIL_ENERGY, report_kind=ReportKind.ACTUAL,
        event_key=rev_dd.event_key,
    )
    surviving = cluster_signals([s_orig, s_rev], window_hours=1.0)
    assert [s.title for s in surviving] == [rev_title]

    se.clear_bias_history()
    verdict = se.compute(surviving, Asset.OIL, now=NOW)
    se.clear_bias_history()
    assert verdict.bias is se.Bias.BEARISH


def test_bls_verb_revision_replaces_old_and_keeps_distinct_period_or_country():
    oct_cpi = "US CPI October Actual 0.5% (Forecast 0.3%)"
    sep_cpi = "US CPI September Actual 0.2% (Forecast 0.2%)"
    uk_cpi = "UK CPI October Actual 0.5% (Forecast 0.3%)"
    rev_oct = "BLS revises US CPI October Actual to 0.1% (Forecast 0.3%)"

    assert is_correction_or_retraction(rev_oct) is True

    sigs = [
        build_signal(
            asset=Asset.GOLD, title=oct_cpi, direction=Direction.BEARISH,
            strength=ImpactStrength.HIGH, importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=20), relevance=0.9, persistence=0.8,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL, event_key="oct_us",
        ),
        build_signal(
            asset=Asset.GOLD, title=sep_cpi, direction=Direction.NEUTRAL,
            strength=ImpactStrength.LOW, importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=25), relevance=0.9, persistence=0.8,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL, event_key="sep_us",
        ),
        build_signal(
            asset=Asset.GOLD, title=uk_cpi, direction=Direction.BEARISH,
            strength=ImpactStrength.HIGH, importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=18), relevance=0.9, persistence=0.8,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL, event_key="oct_uk",
        ),
        build_signal(
            asset=Asset.GOLD, title=rev_oct, direction=Direction.BULLISH,
            strength=ImpactStrength.HIGH, importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=2), relevance=0.9, persistence=0.8,
            category=NewsCategory.INFLATION, report_kind=ReportKind.ACTUAL, event_key="rev_oct_us",
        ),
    ]
    surviving = supersede_corrected_signals(sigs)
    titles = {s.title for s in surviving}
    assert oct_cpi not in titles
    assert rev_oct in titles
    assert sep_cpi in titles
    assert uk_cpi in titles


# ---------------------------------------------------------------------------
# 6. Rewritten ordinary news still detected as duplicate
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "first_title,second_title",
    [
        (
            "Fed official signals rates may stay higher",
            "Fed official signals interest rates may stay higher for longer",
        ),
        (
            "Gold rallies after dovish Fed remarks",
            "Gold rallies sharply after dovish Fed remarks today",
        ),
    ],
)
def test_rewritten_ordinary_news_still_deduplicates(first_title: str, second_title: str):
    d = EventDeduplicator()
    first = d.match(first_title, NOW, now=NOW)
    second = d.match(second_title, NOW + timedelta(minutes=3), now=NOW + timedelta(minutes=3))
    assert first.is_new_event is True
    assert second.is_new_event is False
    assert second.event_key == first.event_key
    assert normalise_tokens("CPI rose 3.2% in August") == normalise_tokens("CPI rose 3.4% in August")


# ---------------------------------------------------------------------------
# 7. End-to-end verification on a temporary copy of the live database
# ---------------------------------------------------------------------------
def test_temp_db_copy_release_dedup_and_revision_recompute(tmp_path, monkeypatch):
    live_db = Path("data/intraday_sentiment.db")
    if not live_db.exists():
        pytest.skip("live database not present")

    temp_db = tmp_path / "intraday_sentiment_copy.db"
    # Use SQLite's online backup API for a transactionally consistent copy
    # (shutil.copy2 can capture a half-written WAL file if the live DB is in use).
    import sqlite3 as _sqlite3
    _src = _sqlite3.connect(str(live_db))
    _dst = _sqlite3.connect(str(temp_db))
    _src.backup(_dst)
    _src.close()
    _dst.close()

    engine = create_engine(f"sqlite:///{temp_db}")
    SessionLocal = sessionmaker(bind=engine)

    from tests.fixed_clock import FIXED_NOW, freeze_now
    from app.config import settings

    freeze_now(monkeypatch)
    monkeypatch.setattr(pipeline, "_dedup", EventDeduplicator())
    monkeypatch.setattr(pipeline, "_dedup_seeded", False)
    monkeypatch.setattr(pipeline, "_calendar_signals", [])
    monkeypatch.setattr(settings, "llm_enabled", False)

    with SessionLocal() as session:
        seeded = pipeline.seed_dedup_index_from_db(session)
        assert seeded >= 0

        # Seed the dedup index with Tankan release headlines so the dedup
        # index has entries to match against regardless of live DB contents.
        pipeline._dedup.seed_from_titles(
            [
                "Japanese Tankan Big Mfg Index Actual 27 (Forecast 26, Previous 23)",
                "Japanese Tankan Big Non-Mfg Index Actual 36 (Forecast 35, Previous 35)",
            ],
            FIXED_NOW,
        )

        # Same figure (27 Mfg) matches the Mfg 27 row (NOT Non-Mfg); a different figure (22 Mfg) stays new!
        tankan_mfg_27 = pipeline._dedup.match(
            "Japanese Tankan Big Mfg Index Actual 27 (Forecast 26, Previous 24)",
            FIXED_NOW, now=FIXED_NOW,
        )
        assert tankan_mfg_27.is_new_event is False
        assert "Mfg" in (tankan_mfg_27.matched_title or "")

        tankan_mfg_22 = pipeline._dedup.match(
            "Japanese Tankan Big Mfg Index Actual 22 (Forecast 25, Previous 24)",
            FIXED_NOW, now=FIXED_NOW,
        )
        assert tankan_mfg_22.is_new_event is True

        # Reset dedup for clean Oil release + wire duplicate + revision test inside temp DB
        pipeline._dedup = EventDeduplicator()

        async def ingest_sequence():
            stats = pipeline.IngestStats()
            articles = [
                RawArticle(
                    guid="temp-eia-1", source="Financial Juice", source_quality="TIER_2_MAJOR",
                    url="https://example.com/eia1",
                    title="EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)",
                    published_raw=(FIXED_NOW - timedelta(minutes=10)).isoformat(),
                ),
                RawArticle(
                    guid="temp-eia-1-dup", source="Reuters", source_quality="TIER_2_MAJOR",
                    url="https://example.com/eia1-dup",
                    title="Reuters: EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M, Previous 0.5M)",
                    published_raw=(FIXED_NOW - timedelta(minutes=8)).isoformat(),
                ),
                RawArticle(
                    guid="temp-eia-rev", source="Financial Juice", source_quality="TIER_2_MAJOR",
                    url="https://example.com/eia-rev",
                    title="REVISED: EIA Crude Oil Inventories Actual 2.4M (Forecast -1.2M)",
                    published_raw=(FIXED_NOW - timedelta(minutes=2)).isoformat(),
                ),
            ]
            for art in articles:
                await pipeline._ingest_article(art, session, stats, use_llm=False, allow_prefilter=True)
            session.flush()
            events = session.scalars(select(NewsEvent).where(NewsEvent.event_key != "")).all()
            oil_articles = session.scalars(
                select(NewsArticle).where(NewsArticle.guid.in_(["temp-eia-1", "temp-eia-1-dup", "temp-eia-rev"]))
            ).all()
            return oil_articles, events

        oil_articles, _events = asyncio.run(ingest_sequence())
        by_guid = {a.guid: a for a in oil_articles}
        assert len(by_guid) == 3

        # Duplicate shares same event_key; revised gets its own event_key
        k1 = by_guid["temp-eia-1"].event_links[0].event.event_key
        k_dup = by_guid["temp-eia-1-dup"].event_links[0].event.event_key
        k_rev = by_guid["temp-eia-rev"].event_links[0].event.event_key
        assert k1 == k_dup
        assert k_rev != k1

        # Recompute sentiment on temp DB copy: revised BEARISH replaces -5.4M BULLISH
        signals, _ = pipeline._recompute_sentiment(session, pipeline.IngestStats(), now=FIXED_NOW)
        oil_surviving = [
            s for s in signals
            if s.asset is Asset.OIL and s.title.startswith(("EIA Crude", "Reuters: EIA", "REVISED: EIA"))
        ]
        # The revised revision should be present and bearish; the original -5.4M BULLISH should be gone
        revised = [s for s in oil_surviving if s.title.startswith("REVISED: EIA")]
        assert len(revised) >= 1, f"Expected revised EIA signal, got: {[s.title for s in oil_surviving]}"
        assert revised[0].direction is Direction.BEARISH
        # Original -5.4M BULLISH should have been superseded
        bullish_54m = [s for s in oil_surviving if s.title.startswith("EIA Crude Oil Inventories Actual -5.4M")]
        assert len(bullish_54m) == 0, f"Expected -5.4M signal to be superseded, got: {[s.title for s in oil_surviving]}"
