"""Failing-first tests for EIA/API crude oil inventory headlines (keyword & LLM paths)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.analysis import news_classifier as nc
from app.analysis import release_surprise as rs
from app.analysis import sentiment_engine as se
from app.analysis import transmission_map as tm
from app.analysis.signal_factory import build_signal
from app.ingestion.base import RawArticle
from app.models.db_models import Base, DroppedArticle, NewsArticle
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
)
from app.services import pipeline

NOW = datetime(2026, 12, 14, 15, 30, tzinfo=timezone.utc)


def _oil_impact(analysis):
    return next((a for a in analysis.assets if a.asset is Asset.OIL), None)


def _mock_llm_returning(monkeypatch, *, oil_direction: str = "BULLISH",
                        oil_magnitude: float = 0.85,
                        importance: str = "MEDIUM",
                        category: str = "Commodity Supply/Demand",
                        other_assets: list[dict] | None = None):
    async def fake_llm(_sys: str, _usr: str):
        assets = [{
            "asset": "USOIL",
            "direction": oil_direction,
            "magnitude": oil_magnitude,
            "horizon": "session",
            "priced_in": False,
            "reason": "Inventory read.",
            "transmission": "Oil inventories -> USOIL",
        }]
        if other_assets:
            assets.extend(other_assets)
        return {
            "category": category,
            "importance": importance,
            "verification": "CONFIRMED",
            "event_title": "Oil inventory release",
            "event_summary": "Oil inventory headline.",
            "relevance_score": 0.9,
            "assets": assets,
        }

    monkeypatch.setattr(nc, "_llm_call", fake_llm)


# ---------------------------------------------------------------------------
# 1. Signed actual-vs-forecast comparisons (negative = draw, positive = build)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title,expected_dir",
    [
        # Bigger draw than forecast: -5.4 < -1.2 -> BULLISH
        ("EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M, Previous 0.5M)", Direction.BULLISH),
        ("EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)", Direction.BULLISH),
        ("EIA Crude Stocks -5.4M vs -1.2M est", Direction.BULLISH),
        # Draw when build was forecast: -2.0 < +1.5 -> BULLISH
        ("API Crude Oil Inventories Actual -2.0M (Forecast 1.5M)", Direction.BULLISH),
        # Smaller build than forecast: +1.5 < +3.0 -> BULLISH
        ("EIA Crude Oil Inventories Actual 1.5M (Forecast 3.0M)", Direction.BULLISH),
        # Smaller draw than forecast: -1.2 > -3.5 -> BEARISH
        ("EIA Crude Oil Inventories Actual -1.2M (Forecast -3.5M)", Direction.BEARISH),
        # Bigger build than forecast: +6.1 > +1.5 -> BEARISH
        ("EIA Crude Oil Inventories Actual 6.1M (Forecast 1.5M)", Direction.BEARISH),
        ("API Crude Oil Inventories Actual 3.1M (Forecast 1.0M)", Direction.BEARISH),
        # Build when draw was forecast: +2.4 > -1.2 -> BEARISH
        ("EIA Crude Oil Inventories Actual 2.4M (Forecast -1.2M)", Direction.BEARISH),
        # Worded draw/build vs forecast
        ("EIA reports crude draw of 5.4M vs forecast 1.2M draw", Direction.BULLISH),
        ("EIA reports crude build of 4.0M vs forecast 1.5M build", Direction.BEARISH),
    ],
)
def test_signed_crude_inventory_keyword_and_llm(monkeypatch, title: str, expected_dir: Direction):
    kw = nc.heuristic_analyze(title, published_at=NOW)
    assert kw.report_kind is ReportKind.ACTUAL
    kw_oil = _oil_impact(kw)
    assert kw_oil is not None
    assert kw_oil.direction is expected_dir
    assert kw_oil.strength in (ImpactStrength.HIGH, ImpactStrength.VERY_HIGH)

    # Even if LLM guesses the opposite sign or MEDIUM importance, deterministic guard corrects it
    wrong_dir = "BEARISH" if expected_dir is Direction.BULLISH else "BULLISH"
    _mock_llm_returning(monkeypatch, oil_direction=wrong_dir, oil_magnitude=0.45, importance="MEDIUM")
    llm = asyncio.run(nc.llm_analyze(title, published_at=NOW))
    assert llm.report_kind is ReportKind.ACTUAL
    llm_oil = _oil_impact(llm)
    assert llm_oil is not None
    assert llm_oil.direction is expected_dir
    assert llm_oil.strength in (ImpactStrength.HIGH, ImpactStrength.VERY_HIGH)


# ---------------------------------------------------------------------------
# 2. Equal to forecast or missing forecast -> NEUTRAL (never use previous!)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title",
    [
        "EIA Crude Oil Inventories Actual -1.2M (Forecast -1.2M)",
        "EIA Crude Oil Inventories Actual 1.5M (Forecast 1.5M)",
        "EIA Crude Oil Inventories Actual -5.4M (Previous -1.2M)",
        "EIA Crude Oil Inventories Actual -5.4M (Forecast -, Previous 0.5M)",
        "EIA Crude Oil Inventories Actual -5.4M",
        "EIA Crude Oil Inventories Actual 2.4M",
        "API Crude Oil Inventories -5.4M vs -1.2M previous",
        "API reports crude oil draw of 4.5M barrels",
        "API Crude Stocks build 2.4M",
    ],
)
def test_equal_or_missing_forecast_stays_neutral_without_previous_fallback(monkeypatch, title: str):
    kw = nc.heuristic_analyze(title, published_at=NOW)
    kw_oil = _oil_impact(kw)
    assert kw_oil is not None
    assert kw_oil.direction is Direction.NEUTRAL

    # Even if LLM hallucinates directional BULLISH/BEARISH from missing-forecast draw/build
    fake_dir = "BEARISH" if "2.4" in title or "build" in title.lower() else "BULLISH"
    _mock_llm_returning(monkeypatch, oil_direction=fake_dir, oil_magnitude=0.80, importance="MEDIUM")
    llm = asyncio.run(nc.llm_analyze(title, published_at=NOW))
    llm_oil = _oil_impact(llm)
    assert llm_oil is not None
    assert llm_oil.direction is Direction.NEUTRAL


def test_crude_surprise_delta_never_uses_previous():
    prints = rs.parse_all("EIA Crude Oil Inventories Actual -5.4M (Previous -1.2M)")
    assert len(prints) == 1
    assert prints[0].forecast is None
    assert rs.surprise_delta(prints[0]) is None


# ---------------------------------------------------------------------------
# 3. Qualitative (no-numbers) draw/build vs expectations
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title,expected_dir",
    [
        ("EIA reports larger-than-expected crude oil inventory draw", Direction.BULLISH),
        ("EIA crude inventory draw bigger than expected", Direction.BULLISH),
        ("EIA reports smaller-than-expected crude oil inventory draw", Direction.BEARISH),
        ("EIA crude draw smaller than forecast", Direction.BEARISH),
        ("API reports bigger-than-expected crude oil build", Direction.BEARISH),
        ("EIA crude inventory build larger than expected", Direction.BEARISH),
        ("EIA crude inventory build smaller than expected", Direction.BULLISH),
        ("API reports smaller-than-expected crude build", Direction.BULLISH),
        ("EIA crude oil draw in line with expectations", Direction.NEUTRAL),
    ],
)
def test_qualitative_no_numbers_crude_expectation_keyword_and_llm(monkeypatch, title: str, expected_dir: Direction):
    kw = nc.heuristic_analyze(title, published_at=NOW)
    kw_oil = _oil_impact(kw)
    assert kw_oil is not None
    assert kw_oil.direction is expected_dir

    wrong_dir = "BEARISH" if expected_dir is Direction.BULLISH else "BULLISH"
    _mock_llm_returning(monkeypatch, oil_direction=wrong_dir, oil_magnitude=0.50, importance="MEDIUM")
    llm = asyncio.run(nc.llm_analyze(title, published_at=NOW))
    llm_oil = _oil_impact(llm)
    assert llm_oil is not None
    assert llm_oil.direction is expected_dir


# ---------------------------------------------------------------------------
# 4. Never dropped as low impact (Section B / pipeline ingest)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title",
    [
        "EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)",
        "EIA Crude Oil Inventories Actual -1.2M (Forecast -1.2M)",
        "EIA Crude Oil Inventories Actual -5.4M (Previous -1.2M)",
        "EIA Crude Oil Inventories Actual -1.2M (Forecast -)",
        "API Crude Oil Inventories Actual 3.1M (Forecast 1.0M)",
        "EIA crude inventory build smaller than expected",
    ],
)
def test_valid_inventory_release_never_dropped_section_b(monkeypatch, title: str):
    kw = nc.heuristic_analyze(title, published_at=NOW)
    assert nc.is_section_b_verdict(kw, llm_used=False) is True

    _mock_llm_returning(monkeypatch, oil_direction="NEUTRAL", oil_magnitude=0.0, importance="LOW")
    llm = asyncio.run(nc.llm_analyze(title, published_at=NOW))
    assert llm.importance in (EconomicImportance.HIGH, EconomicImportance.VERY_HIGH)
    assert nc.is_section_b_verdict(llm, llm_used=True) is True


def test_valid_inventory_release_retained_in_pipeline_temp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "test_eia_retain.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    from app.config import settings
    monkeypatch.setattr(settings, "drop_low_impact_articles", True)
    monkeypatch.setattr(settings, "only_llm_verdict_may_drop", True)

    titles = [
        "EIA Crude Oil Inventories Actual -1.2M (Forecast -1.2M)",
        "EIA Crude Oil Inventories Actual -5.4M (Forecast -)",
    ]

    async def fake_analyze(title: str, body: str = "", published_at=None):
        _mock_llm_returning(monkeypatch, oil_direction="NEUTRAL", oil_magnitude=0.0, importance="LOW")
        res = await nc.llm_analyze(title, body, published_at=published_at)
        return res, True, "ok"

    monkeypatch.setattr(pipeline, "analyze_article", fake_analyze)

    async def run_ingest():
        from tests.fixed_clock import FIXED_NOW, freeze_now
        freeze_now(monkeypatch)
        stats = pipeline.IngestStats()
        with SessionLocal() as session:
            for idx, title in enumerate(titles):
                art = RawArticle(
                    guid=f"eia-retain-{idx}",
                    source="Financial Juice",
                    source_quality="TIER_2_MAJOR",
                    url=f"https://example.com/{idx}",
                    title=title,
                    published_raw=FIXED_NOW.isoformat(),
                )
                await pipeline._ingest_article(
                    art, session, stats,
                    use_llm=True, allow_prefilter=False,
                )
            session.commit()
            kept = session.scalars(select(NewsArticle)).all()
            dropped = session.scalars(select(DroppedArticle)).all()
            return kept, dropped

    kept, dropped = asyncio.run(run_ingest())
    assert len(kept) == 2
    assert len(dropped) == 0


# ---------------------------------------------------------------------------
# 5. EIA is official figure; API is lower weight
# ---------------------------------------------------------------------------
def test_eia_outweighs_api_for_equal_surprise():
    eia_title = "EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)"
    api_title = "API Crude Oil Inventories Actual -5.4M (Forecast -1.2M)"

    eia_kw = nc.heuristic_analyze(eia_title, published_at=NOW)
    api_kw = nc.heuristic_analyze(api_title, published_at=NOW)
    eia_oil = _oil_impact(eia_kw)
    api_oil = _oil_impact(api_kw)
    assert eia_oil is not None and api_oil is not None

    eia_sig = build_signal(
        asset=Asset.OIL, title=eia_title, direction=eia_oil.direction,
        strength=eia_oil.strength, importance=eia_kw.importance,
        published_at=NOW - timedelta(minutes=5),
        relevance=eia_oil.relevance, persistence=eia_oil.persistence,
        category=eia_kw.category, report_kind=eia_kw.report_kind,
        surprise_weight=rs.surprise_weight(rs.parse(eia_title), eia_title),
    )
    api_sig = build_signal(
        asset=Asset.OIL, title=api_title, direction=api_oil.direction,
        strength=api_oil.strength, importance=api_kw.importance,
        published_at=NOW - timedelta(minutes=5),
        relevance=api_oil.relevance, persistence=api_oil.persistence,
        category=api_kw.category, report_kind=api_kw.report_kind,
        surprise_weight=rs.surprise_weight(rs.parse(api_title), api_title),
    )

    se.clear_bias_history()
    se.compute([eia_sig], Asset.OIL, now=NOW)
    se.clear_bias_history()
    se.compute([api_sig], Asset.OIL, now=NOW)
    se.clear_bias_history()

    assert api_sig.final_weight > 0.0
    assert eia_sig.final_weight > api_sig.final_weight


# ---------------------------------------------------------------------------
# 6. Gasoline / distillate stocks must not be read as crude stocks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title,llm_dir",
    [
        ("EIA Gasoline Inventories Actual 3.5M (Forecast 1.0M)", "BEARISH"),
        ("EIA Distillates Stocks Actual -2.1M (Forecast 0.5M)", "BULLISH"),
        ("API Weekly Gasoline Stocks Actual -1.8M (Forecast 0.4M)", "BULLISH"),
        ("EIA Heating Oil Stocks Actual 2.0M (Forecast -0.5M)", "BEARISH"),
    ],
)
def test_gasoline_and_distillate_stocks_not_read_as_crude(monkeypatch, title: str, llm_dir: str):
    assert rs.parse_all(title) == []
    kw = nc.heuristic_analyze(title, published_at=NOW)
    kw_oil = _oil_impact(kw)
    if kw_oil is not None:
        assert kw_oil.direction is Direction.NEUTRAL

    _mock_llm_returning(monkeypatch, oil_direction=llm_dir, oil_magnitude=0.75, importance="MEDIUM")
    llm = asyncio.run(nc.llm_analyze(title, published_at=NOW))
    llm_oil = _oil_impact(llm)
    if llm_oil is not None:
        assert llm_oil.direction is Direction.NEUTRAL


def test_mixed_gasoline_and_crude_reads_only_crude_clause(monkeypatch):
    # Gasoline build must not contaminate inline crude (should be NEUTRAL)
    inline_crude = (
        "EIA Crude Oil Inventories Actual -1.2M (Forecast -1.2M); "
        "Gasoline Inventories Actual 3.5M (Forecast 1.0M)"
    )
    kw = nc.heuristic_analyze(inline_crude, published_at=NOW)
    assert _oil_impact(kw).direction is Direction.NEUTRAL

    # Preceding gasoline build must not contaminate crude draw
    crude_second = (
        "EIA Gasoline Inventories Actual 3.5M (Forecast 1.0M); "
        "Crude Oil Inventories Actual -5.4M (Forecast -1.2M)"
    )
    kw2 = nc.heuristic_analyze(crude_second, published_at=NOW)
    assert _oil_impact(kw2).direction is Direction.BULLISH


# ---------------------------------------------------------------------------
# 7. Unchanged behaviour for other assets and releases
# ---------------------------------------------------------------------------
def test_other_releases_and_assets_unchanged():
    # CPI missing forecast STILL falls back to previous
    cpi_print = rs.ReleasePrint(0.5, None, 0.2, "US CPI m/m")
    assert rs.surprise_delta(cpi_print) == pytest.approx(0.3)
    assert rs.direction_for(Asset.GOLD, cpi_print, Direction.BULLISH) is Direction.BEARISH

    # Crude inventory release keeps Gold/Silver/BTC/Equity non-directional
    crude = nc.heuristic_analyze("EIA Crude Oil Inventories Actual -5.4M (Forecast -1.2M)", published_at=NOW)
    for impact in crude.assets:
        if impact.asset is not Asset.OIL:
            assert impact.direction not in (Direction.BULLISH, Direction.BEARISH)


def test_system_prompt_documents_crude_inventory_rules():
    assert "Forecast" in nc.SYSTEM_PROMPT or "forecast" in nc.SYSTEM_PROMPT
    assert "gasoline" in nc.SYSTEM_PROMPT.lower()
    assert "distillate" in nc.SYSTEM_PROMPT.lower()
