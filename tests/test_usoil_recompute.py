"""
Regression test: USOIL/Asset.OIL rows must not crash the sentiment recompute.

Reproduces the 2026-10-06 incident where 399 legacy asset_impact rows carrying
asset='USOIL' caused ``Asset(impact.asset)`` to raise ``ValueError`` inside
``_recompute_sentiment``, which killed every pipeline tick.

After the fix:
  1. ``_purge_unroutable_impacts`` deletes non-Asset rows before the recompute.
  2. ``_recompute_sentiment`` skips unroutable rows defensively (never raises).
"""

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.models.db_models import AssetImpact, Base, NewsArticle
from app.models.enums import Asset
from app.services.pipeline import _recompute_sentiment, _purge_unroutable_impacts
from app.services.pipeline import IngestStats


def _setup_db(tmp_path):
    db_path = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    return engine


def _insert_unroutable_rows(engine):
    """Insert legacy unroutable impact rows (with parent articles) that should be purged."""
    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as session:
        for i in range(5):
            art = NewsArticle(
                guid=f"legacy-unroutable-{i}",
                source="test",
                source_quality="TIER_2_MAJOR",
                url=f"http://test.example/{i}",
                title=f"Legacy story {i}",
                body="Test body about legacy asset.",
            )
            session.add(art)
            session.flush()
            session.add(
                AssetImpact(
                    asset="NATGAS",
                    article_id=art.id,
                    direction="BEARISH",
                    strength="HIGH",
                    relevance=1.0,
                    persistence=1.0,
                    transmission="LEGACY_NEWS",
                    reason="legacy row - should be purged",
                    metal_character=None,
                )
            )
        session.commit()
    return SessionLocal


def test_purge_removes_unroutable_assets(tmp_path):
    """_purge_unroutable_impacts must delete all rows whose asset is NOT in Asset."""
    engine = _setup_db(tmp_path)
    SessionLocal = _insert_unroutable_rows(engine)

    with SessionLocal() as session:
        before = session.execute(
            text("SELECT COUNT(*) FROM asset_impact WHERE asset = 'NATGAS'")
        ).scalar()
        assert before == 5

        purged = _purge_unroutable_impacts(session)
        session.commit()

        after = session.execute(
            text("SELECT COUNT(*) FROM asset_impact WHERE asset = 'NATGAS'")
        ).scalar()
        assert after == 0
        assert purged == 5


def test_recompute_does_not_crash_on_unroutable(tmp_path):
    """
    Even if unroutable rows survive the purge, ``_recompute_sentiment`` must
    skip them instead of raising ``ValueError`` from ``Asset(impact.asset)``.
    """
    engine = _setup_db(tmp_path)

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as session:
        from datetime import datetime, timezone, timedelta
        now = datetime.now(timezone.utc)
        art = NewsArticle(
            guid="test-unroutable-1",
            source="test",
            source_quality="TIER_2_MAJOR",
            url="http://test.example/unroutable",
            title="Unroutable legacy crash test",
            body="Test body about unroutable asset.",
            published_at_utc=now,
            is_today=True,
        )
        session.add(art)
        session.flush()
        session.add(
            AssetImpact(
                asset="NATGAS",
                article_id=art.id,
                direction="BEARISH",
                strength="HIGH",
                relevance=1.0,
                persistence=1.0,
                transmission="LEGACY_NEWS",
                reason="legacy row - should be skipped",
                metal_character=None,
            )
        )
        session.commit()

    # Patch calendar signals to empty
    import app.services.pipeline as p
    p._calendar_signals = []

    stats = IngestStats()
    with SessionLocal() as session:
        signals, regime = _recompute_sentiment(session, stats)
        # The unroutable row was skipped, not crashed on
        assert stats.skipped_unroutable == 1
        # The unroutable row should still exist (recompute skips, doesn't delete)
        rem = session.execute(
            text("SELECT COUNT(*) FROM asset_impact WHERE asset = 'NATGAS'")
        ).scalar()
        assert rem == 1
        # Only the unroutable impact exists → no valid signals
        assert len(signals) == 0


def test_supported_assets_enum_includes_oil():
    """Asset.OIL ('USOIL') is a supported first-class asset."""
    assets = {a.value for a in Asset}
    assert "USOIL" in assets
    assert "XAUUSD" in assets
    assert "XAGUSD" in assets
    assert "BTCUSD" in assets
    assert "EQUITY" in assets


# ---------------------------------------------------------------------------
# Oil (USOIL) transmission spec, keyword path, LLM prompt/schema & scoring
# ---------------------------------------------------------------------------
def _score_oil_headline(title: str, *, pair_confirm: bool = False):
    from datetime import datetime, timedelta, timezone
    from app.analysis import news_classifier as nc
    from app.analysis import sentiment_engine as se
    from app.analysis.cue_rules import detect_category
    from app.analysis.signal_factory import build_signal
    from app.models.enums import Direction, EconomicImportance, ImpactStrength

    now = datetime(2026, 10, 14, 14, 30, tzinfo=timezone.utc)
    se.clear_bias_history()
    cat = detect_category(title)
    ana = nc.heuristic_analyze(title)
    oil = next((a for a in ana.assets if a.asset is Asset.OIL), None)
    if oil is None:
        return se.compute([], Asset.OIL, now=now), Direction.NEUTRAL
    sig = build_signal(
        asset=Asset.OIL,
        title=title,
        direction=oil.direction,
        strength=ImpactStrength.HIGH if oil.direction in (Direction.BULLISH, Direction.BEARISH) else ImpactStrength.LOW,
        importance=EconomicImportance.HIGH,
        published_at=now - timedelta(minutes=10),
        relevance=oil.relevance,
        persistence=oil.persistence,
        category=cat,
        report_kind=ana.report_kind,
    )
    sigs = [sig]
    if pair_confirm:
        sigs.append(
            build_signal(
                asset=Asset.OIL,
                title=f"{title} (corroborating wire)",
                direction=oil.direction,
                strength=ImpactStrength.HIGH,
                importance=EconomicImportance.HIGH,
                published_at=now - timedelta(minutes=8),
                relevance=oil.relevance,
                persistence=oil.persistence,
                category=cat,
                report_kind=ana.report_kind,
                cluster_id="confirm-2",
            )
        )
    res = se.compute(sigs, Asset.OIL, now=now)
    se.clear_bias_history()
    return res, oil.direction


def test_oil_transmission_map_matches_spec():
    from app.analysis import transmission_map as tm
    from app.analysis.cue_rules import TRANSMISSION
    from app.models.enums import Direction

    for name in ("OIL_SUPPLY_TIGHTNESS", "GEOPOLITICAL_RISK", "CHINA_DEMAND", "INDUSTRIAL_DEMAND"):
        entry = tm.transmission(tm.EventType(name), Asset.OIL)
        assert entry.sign == 1 and entry.magnitude > 0.0, name
    for name in ("OIL_SUPPLY_GLUT", "GEOPOLITICAL_DEESCALATION", "BANKING_STRESS", "RECESSION_CUT"):
        entry = tm.transmission(tm.EventType(name), Asset.OIL)
        assert entry.sign == -1 and entry.magnitude > 0.0, name
    for name in (
        "RISK_ON", "RISK_OFF", "STRONG_USD", "WEAK_USD",
        "HAWKISH_POLICY", "DOVISH_POLICY", "RISING_YIELDS", "FALLING_YIELDS",
        "REAL_YIELDS_RISING", "REAL_YIELDS_FALLING", "HOT_INFLATION", "COOL_INFLATION",
        "STRONG_JOBS", "WEAK_JOBS", "RATE_REPRICING", "TIPS_AUCTION",
        "BREAKEVENS_RISING", "BREAKEVENS_FALLING", "LIQUIDITY_EASING", "LIQUIDITY_TIGHTENING",
        "COMMODITY_SUPPLY", "GOLD_ETF_FLOW_IN", "CENTRAL_BANK_GOLD_BUYING",
        "SILVER_INDUSTRIAL_DEMAND", "BTC_ETF_FLOW", "CRYPTO_HACK", "REGULATION_CLAMP",
        "EARNINGS_BEAT", "INDEX_FLOW", "GENERAL_MACRO",
    ):
        entry = tm.transmission(tm.EventType(name), Asset.OIL)
        assert entry.sign == 0 and entry.magnitude == 0.0, name
        assert entry.direction is Direction.NEUTRAL, name

    assert Asset.OIL in TRANSMISSION[Direction.BULLISH.value]
    assert Asset.OIL in TRANSMISSION[Direction.BEARISH.value]


@pytest.mark.parametrize(
    "title,expected_bias,needs_confirm",
    [
        ("OPEC+ agrees to extend 2.2 mb/d voluntary output cuts through next quarter", "BULLISH", False),
        ("EIA reports US crude inventories fell by 5.4M barrels vs 1.2M draw forecast", "BULLISH", False),
        ("EIA reports unexpected 6.1M barrel build in US crude stocks as refinery runs drop", "BEARISH", False),
        ("Missile attacks halt commercial oil tanker transit through the Strait of Hormuz", "BULLISH", False),
        ("Saudi Arabia and UAE signal plans to raise crude output ahead of schedule", "BEARISH", True),
        ("US tightens sanctions on Iranian crude exports and shadow-fleet tankers", "BULLISH", False),
        ("IEA cuts global oil demand growth forecast on weak Chinese industrial activity", "BEARISH", True),
        ("Clinical trial shows new drug relieves vascular pathway blockade in patients", "NEUTRAL", False),
        ("Iran\u2019s Oil Trade Faces a Fresh Wave of U.S. Sanctions", "BULLISH", False),
        ("IEA Tempers Forecast of 2027 Oil Glut as Supply Dips", "BULLISH", True),
        ("Oil Prices Slide as Recovering Gulf Exports Ease Supply Fears", "BEARISH", False),
        ("U.S. naval blockade against Iran could trigger escalation as Tehran runs out of oil revenue", "BULLISH", False),
        ("Brent crude futures settle at $84.77/bbl, down $5.41, 6%.", "NEUTRAL", False),
        ("Nigeria Is Selling More Oil but Still Pumping Well Short of 2 Million Bpd", "NEUTRAL", False),
        ("Fed's Cook: Fed rate hikes so far have not been 'enough'.", "NEUTRAL", False),
        ("Fed's Waller: Need to see inflation declines sticking before cuts.", "NEUTRAL", False),
        ("Payroll employment essentially unchanged in November 2026 - Bureau of Labor Statistics (.gov)", "NEUTRAL", False),
    ],
)
def test_oil_keyword_path_golden_and_real_headlines(title: str, expected_bias: str, needs_confirm: bool):
    res, heur_dir = _score_oil_headline(title, pair_confirm=needs_confirm)
    assert heur_dir.value == expected_bias
    assert res.bias.value == expected_bias


def test_oil_conditional_geopolitics_and_demand_stress():
    from app.analysis import transmission_map as tm
    from app.models.enums import Direction, NewsCategory

    assert tm.resolve(
        "Missile strikes target refinery and tanker shipping lane in Red Sea",
        NewsCategory.GEOPOLITICS,
    )[Asset.OIL].direction is Direction.BULLISH
    assert tm.resolve(
        "Ceasefire eases tensions in Strait of Hormuz as tanker transit resumes",
        NewsCategory.GEOPOLITICS,
    )[Asset.OIL].direction is Direction.BEARISH
    unrelated = tm.resolve(
        "Border clash escalates after artillery strikes between Armenia and Azerbaijan",
        NewsCategory.GEOPOLITICS,
    )
    assert unrelated[Asset.GOLD].direction is Direction.BULLISH
    assert unrelated[Asset.OIL].direction is Direction.NEUTRAL

    assert tm.resolve(
        "China manufacturing PMI expands sharply as factory output improves",
        NewsCategory.CHINA,
    )[Asset.OIL].direction is Direction.BULLISH
    assert tm.resolve(
        "China factory output slumps as manufacturing PMI contracts",
        NewsCategory.CHINA,
    )[Asset.OIL].direction is Direction.BEARISH
    assert tm.resolve(
        "Regional bank collapse sparks banking crisis and credit crunch",
        NewsCategory.BANKING_FINANCIAL_STRESS,
    )[Asset.OIL].direction is Direction.BEARISH
    assert tm.resolve(
        "Fed delivers emergency rate cut amid sharp recession downturn",
        NewsCategory.CENTRAL_BANK,
    )[Asset.OIL].direction is Direction.BEARISH


def test_oil_llm_prompt_schema_and_analyze(monkeypatch):
    import asyncio
    from datetime import datetime, timedelta, timezone
    from app.analysis import news_classifier as nc
    from app.analysis import sentiment_engine as se
    from app.analysis.llm_schema import validate_llm_payload
    from app.analysis.signal_factory import build_signal
    from app.models.enums import Direction

    assert "USOIL" in nc.SYSTEM_PROMPT
    assert "XAUUSD|XAGUSD|BTCUSD|EQUITY|USOIL" in nc.SYSTEM_PROMPT

    parsed = validate_llm_payload({
        "category": "Geopolitics",
        "importance": "VERY_HIGH",
        "verification": "CONFIRMED",
        "event_title": "Hormuz tanker disruption",
        "event_summary": "Tanker transit halted in Strait of Hormuz.",
        "relevance_score": 0.95,
        "assets": [
            {"asset": a, "direction": "BULLISH" if a in ("XAUUSD", "XAGUSD", "USOIL") else "BEARISH", "magnitude": 0.8}
            for a in ("XAUUSD", "XAGUSD", "BTCUSD", "EQUITY", "USOIL")
        ],
    })
    assert [x.asset for x in parsed.assets] == [Asset.GOLD, Asset.SILVER, Asset.BITCOIN, Asset.EQUITY, Asset.OIL]

    now = datetime(2026, 10, 14, 14, 30, tzinfo=timezone.utc)
    for title, llm_dir, mag in (
        ("OPEC+ agrees to extend 2.2 mb/d voluntary output cuts through next quarter", "BULLISH", 0.85),
        ("EIA reports unexpected 6.1M barrel build in US crude stocks as refinery runs drop", "BEARISH", 0.80),
        ("Nigeria Is Selling More Oil but Still Pumping Well Short of 2 Million Bpd", "NEUTRAL", 0.0),
    ):
        async def fake_llm(_sys, _usr, _dir=llm_dir, _mag=mag, _t=title):
            assert "USOIL" in _sys
            return {
                "category": "Oil/Energy",
                "importance": "HIGH",
                "verification": "CONFIRMED",
                "event_title": "Oil event",
                "event_summary": _t,
                "relevance_score": 0.9,
                "assets": [{
                    "asset": "USOIL",
                    "direction": _dir,
                    "magnitude": _mag,
                    "horizon": "session",
                    "priced_in": False,
                    "reason": "Oil supply/balance read.",
                    "transmission": "Oil catalyst -> USOIL",
                }],
            }

        monkeypatch.setattr(nc, "_llm_call", fake_llm)
        analysis = asyncio.run(nc.llm_analyze(title))
        assert analysis.assets[0].asset is Asset.OIL
        assert analysis.assets[0].direction is Direction(llm_dir)
        se.clear_bias_history()
        sig = build_signal(
            asset=Asset.OIL, title=title, direction=analysis.assets[0].direction,
            strength=analysis.assets[0].strength, importance=analysis.importance,
            published_at=now - timedelta(minutes=5), relevance=analysis.assets[0].relevance,
            persistence=analysis.assets[0].persistence, category=analysis.category,
        )
        assert se.compute([sig], Asset.OIL, now=now).bias.value == llm_dir

    async def fake_price_hallucination(_sys, _usr):
        return {
            "category": "Oil/Energy",
            "importance": "LOW",
            "verification": "CONFIRMED",
            "event_title": "Brent futures settle",
            "event_summary": "Brent fell 6%.",
            "relevance_score": 0.5,
            "assets": [{
                "asset": "USOIL", "direction": "BEARISH", "magnitude": 0.6,
                "horizon": "intraday", "priced_in": False,
                "reason": "Brent fell 6%", "transmission": "Price drop -> bearish",
            }],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_price_hallucination)
    pure_price = asyncio.run(nc.llm_analyze("Brent crude futures settle at $84.77/bbl, down $5.41, 6%."))
    assert pure_price.assets == []
