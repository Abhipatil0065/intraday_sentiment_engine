"""Tests for Equities (EQUITY) scoring across US, Europe, and Asia on keyword and LLM paths."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.analysis import news_classifier as nc
from app.analysis import sentiment_engine as se
from app.analysis import transmission_map as tm
from app.analysis.equity_card import (
    GLOBAL_SHOCK_CARRYOVER,
    build_all_equity_cards,
    build_equity_card,
    region_signals,
)
from app.analysis.signal_factory import build_signal
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    SessionName,
)


NOW = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "headline,expected",
    [
        ("S&P 500 rises as Fed signals dovish pivot and liquidity easing", Direction.BULLISH),
        ("Fed expands balance sheet via QE liquidity injection", Direction.BULLISH),
        ("Nasdaq slides as Fed stays hawkish and Treasury yields rise", Direction.BEARISH),
        ("Wall Street drops as QT balance sheet runoff accelerates", Direction.BEARISH),
        ("Hotter than expected US CPI inflation accelerates above forecast", Direction.BEARISH),
        ("US stocks rally as CPI inflation slows below forecasts", Direction.BULLISH),
        ("Nonfarm payrolls beat forecasts as hiring surges in US", Direction.MIXED),
        ("US payrolls miss forecasts as unemployment rises", Direction.MIXED),
        ("Fed delivers emergency rate cut amid sharp recession downturn", Direction.BEARISH),
        ("Nvidia beats Q3 earnings estimates and raises guidance", Direction.BULLISH),
        ("Apple cuts revenue outlook after weak quarter misses estimates", Direction.BEARISH),
        ("Flight to quality and risk aversion trigger broad risk-off selling", Direction.BEARISH),
        ("Regional bank collapse sparks banking crisis and credit crunch", Direction.BEARISH),
        ("2 More Oil Tankers Attacked Near Strait of Hormuz", Direction.BEARISH),
        ("Full ceasefire declared, tensions ease across the border", Direction.BULLISH),
        ("OPEC+ agrees to extend steep crude output cuts tightening supply", Direction.BEARISH),
        ("IEA warns of surging global crude oil surplus as inventories build", Direction.NEUTRAL),
        ("US dollar surges to multi-month high as DXY rises", Direction.NEUTRAL),
        ("US dollar weakens as DXY falls broadly", Direction.NEUTRAL),
        # Europe headlines
        ("DAX climbs as ECB signals rate cut and cools inflation worries", Direction.BULLISH),
        ("FTSE falls as Bank of England raises rates amid sticky inflation", Direction.BEARISH),
        ("ASML beats quarterly earnings estimates and raises guidance in Europe", Direction.BULLISH),
        # Asia headlines
        ("Hang Seng climbs as PBOC cuts rates and adds liquidity easing", Direction.BULLISH),
        ("Nikkei drops as Bank of Japan raises rates", Direction.BEARISH),
        ("Toyota raises profit outlook after strong quarter beats estimates in Japan", Direction.BULLISH),
        # Routine battlefield filter preserved
        (
            "Russia strikes logistics center in Ukraine's Dnipropetrovsk region: Russian newswires cite defense ministry",
            Direction.NEUTRAL,
        ),
    ],
)
def test_equity_keyword_transmission_rules(headline: str, expected: Direction):
    cat = nc.detect_category(headline)
    resolved = tm.resolve(headline, cat)
    assert resolved[Asset.EQUITY].direction is expected, (
        f"Expected {expected} for {headline!r}, got {resolved[Asset.EQUITY]}"
    )


def test_regional_isolation_for_local_headlines_across_us_europe_asia():
    us_sig = build_signal(
        asset=Asset.EQUITY,
        title="Nvidia beats quarterly earnings estimates and raises guidance",
        direction=Direction.BULLISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=1.0,
        persistence=0.7,
        category=NewsCategory.EQUITIES,
    )
    eu_sig = build_signal(
        asset=Asset.EQUITY,
        title="ASML beats Q3 earnings estimates and raises guidance in Europe",
        direction=Direction.BULLISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=1.0,
        persistence=0.7,
        category=NewsCategory.EQUITIES,
    )
    asia_sig = build_signal(
        asset=Asset.EQUITY,
        title="Toyota raises profit guidance after strong quarter in Japan",
        direction=Direction.BULLISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=1.0,
        persistence=0.7,
        category=NewsCategory.EQUITIES,
    )

    assert [s.title for s in region_signals([us_sig, eu_sig, asia_sig], SessionName.US)] == [us_sig.title]
    assert [s.title for s in region_signals([us_sig, eu_sig, asia_sig], SessionName.EUROPE)] == [eu_sig.title]
    assert [s.title for s in region_signals([us_sig, eu_sig, asia_sig], SessionName.ASIA)] == [asia_sig.title]


def test_major_global_shock_carries_over_at_reduced_weight_and_routine_war_filtered():
    global_shock = build_signal(
        asset=Asset.EQUITY,
        title="2 More Oil Tankers Attacked Near Strait of Hormuz",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.60,
        persistence=0.75,
        category=NewsCategory.GEOPOLITICS,
    )
    regional_us_shock = build_signal(
        asset=Asset.EQUITY,
        title="S&P 500 plunges as US regional bank collapse sparks banking crisis",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=1.0,
        persistence=0.90,
        category=NewsCategory.BANKING_FINANCIAL_STRESS,
    )
    routine_war = build_signal(
        asset=Asset.EQUITY,
        title="Russia strikes logistics center in Ukraine's Dnipropetrovsk region: Russian newswires cite defense ministry",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.60,
        persistence=0.75,
        category=NewsCategory.GEOPOLITICS,
    )

    # Hormuz global shock carries over to US, EUROPE, and ASIA at reduced weight.
    cards = build_all_equity_cards([global_shock], now=NOW)
    for region in ("US", "EUROPE", "ASIA"):
        assert cards[region]["bias"] == "BEARISH"
        assert cards[region]["contributing_articles"] == 1

    # Regional US shock weighs full weight in US, reduced weight (GLOBAL_SHOCK_CARRYOVER) in EU & ASIA.
    us_copy = region_signals([regional_us_shock], SessionName.US)[0]
    eu_copy = region_signals([regional_us_shock], SessionName.EUROPE)[0]
    asia_copy = region_signals([regional_us_shock], SessionName.ASIA)[0]
    assert us_copy.relevance > eu_copy.relevance
    assert eu_copy.relevance == pytest.approx(us_copy.relevance * GLOBAL_SHOCK_CARRYOVER)
    assert asia_copy.relevance == pytest.approx(us_copy.relevance * GLOBAL_SHOCK_CARRYOVER)

    # Routine battlefield update never leaks into regional equity cards.
    routine_cards = build_all_equity_cards([routine_war], now=NOW)
    for region in ("US", "EUROPE", "ASIA"):
        assert routine_cards[region]["bias"] == "NEUTRAL"


def test_single_geopolitics_discount_for_equity():
    # Pure geopolitics for EQUITY uses asset_sensitivity = 1.0 (single discount via relevance)
    # even when the headline is categorized as EQUITIES rather than GEOPOLITICS.
    common = dict(
        asset=Asset.EQUITY,
        title="S&P 500 drops as Israel launches missile strike, ceasefire collapses",
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.50,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
    )
    w_eq_cat = se._signal_weight(build_signal(category=NewsCategory.EQUITIES, **common), NOW)
    w_geo_cat = se._signal_weight(build_signal(category=NewsCategory.GEOPOLITICS, **common), NOW)
    assert w_eq_cat > 0.40
    assert w_geo_cat > 0.40


def test_equity_llm_prompt_and_deterministic_guards(monkeypatch):
    prompt = nc.SYSTEM_PROMPT.lower()
    assert "equities" in prompt
    assert "recession-driven rate cuts" in prompt
    assert "oil supply gluts" in prompt

    # Even if LLM emits wrong direction on jobs alone, USD, oil glut, or recession cut, guards enforce rules.
    cases = [
        (
            "Nonfarm payrolls beat forecasts as hiring surges in US",
            "Employment",
            Direction.BULLISH,
            Direction.MIXED,
        ),
        (
            "Fed delivers emergency rate cut amid sharp recession downturn",
            "Central Bank",
            Direction.BULLISH,
            Direction.BEARISH,
        ),
        (
            "US dollar surges to multi-month high as DXY rises",
            "USD/DXY",
            Direction.BEARISH,
            Direction.NEUTRAL,
        ),
        (
            "IEA warns of surging global crude surplus as inventories build",
            "Oil/Energy",
            Direction.BULLISH,
            Direction.NEUTRAL,
        ),
    ]

    for title, cat, raw_dir, want_dir in cases:
        async def fake_llm(_sys, _usr, _t=title, _c=cat, _d=raw_dir):
            return {
                "category": _c,
                "importance": "HIGH",
                "verification": "CONFIRMED",
                "event_title": _t,
                "event_summary": _t,
                "relevance_score": 0.9,
                "assets": [{
                    "asset": "EQUITY",
                    "direction": _d.value,
                    "magnitude": 0.8,
                    "horizon": "session",
                    "priced_in": False,
                    "reason": "Test LLM output.",
                    "transmission": "Event -> EQUITY",
                }],
            }

        monkeypatch.setattr(nc, "_llm_call", fake_llm)
        res = asyncio.run(nc.llm_analyze(title))
        eq_impacts = [a for a in res.assets if a.asset is Asset.EQUITY]
        assert len(eq_impacts) == 1
        assert eq_impacts[0].direction is want_dir, f"{title!r}: got {eq_impacts[0].direction}, want {want_dir}"
