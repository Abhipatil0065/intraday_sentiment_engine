"""Tests verifying routine war-update filtering, escalation gating, and fighting deduplication."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.analysis import news_classifier as nc
from app.analysis import sentiment_engine as se
from app.analysis import transmission_map as tm
from app.analysis.news_classifier import detect_category
from app.analysis.signal_factory import build_signal
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
)


ROUTINE_HEADLINES = (
    "Russia strikes logistics center in Ukraine's Dnipropetrovsk region: Russian newswires cite defense ministry",
    "Russia strikes four cargo ships in Black Sea used by Ukraine for military use, Russian newswires quote defence ministry",
    "Trump on Iran war: we may go offensive",
    "Ukrainian drones hit military ammo depot in Belgorod overnight",
    "Artillery shelling continues along Donetsk front line as troops advance",
)

MAJOR_ESCALATIONS = (
    ("Missile strike widens as sanctions bite amid escalating conflict", {Asset.GOLD, Asset.SILVER}),
    ("Middle East ceasefire talks collapse after overnight airstrikes on port infrastructure", {Asset.GOLD, Asset.SILVER}),
    ("2 More Oil Tankers Attacked Near Strait of Hormuz", {Asset.GOLD, Asset.SILVER, Asset.OIL}),
    ("US tightens sanctions on Iranian crude exports and shadow-fleet tankers", {Asset.GOLD, Asset.SILVER, Asset.OIL}),
    ("Russia launches massive strikes on Ukraine energy grid", {Asset.GOLD, Asset.SILVER}),
)


@pytest.mark.parametrize("headline", ROUTINE_HEADLINES)
def test_routine_battlefield_updates_are_neutral_on_keyword_path(headline: str):
    cat = detect_category(headline)
    resolved = tm.resolve(headline, cat)
    for asset in Asset:
        assert resolved[asset].direction is Direction.NEUTRAL, (
            f"{asset.value} expected NEUTRAL for {headline!r}, got {resolved[asset].direction}"
        )

    analysis = nc.heuristic_analyze(headline)
    for impact in analysis.assets:
        assert impact.direction is Direction.NEUTRAL

    now = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
    se.clear_bias_history()
    for asset in Asset:
        sig = build_signal(
            asset=asset,
            title=headline,
            direction=Direction.BULLISH,
            strength=ImpactStrength.HIGH,
            importance=EconomicImportance.HIGH,
            published_at=now - timedelta(minutes=5),
            relevance=0.9,
            persistence=0.8,
            category=NewsCategory.GEOPOLITICS,
            mode="llm",
        )
        res = se.compute([sig], asset, now=now)
        assert res.bias is se.Bias.NEUTRAL, (
            f"se.compute expected NEUTRAL for routine headline on {asset.value}, got {res.bias}"
        )


def test_major_escalations_still_score_on_keyword_and_engine():
    now = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
    for headline, expected_bullish in MAJOR_ESCALATIONS:
        cat = detect_category(headline)
        resolved = tm.resolve(headline, cat)
        for asset in expected_bullish:
            assert resolved[asset].direction is Direction.BULLISH, (
                f"{asset.value} expected BULLISH for {headline!r}, got {resolved[asset].direction}"
            )
            se.clear_bias_history()
            sig = build_signal(
                asset=asset,
                title=headline,
                direction=resolved[asset].direction,
                strength=ImpactStrength.VERY_HIGH,
                importance=EconomicImportance.VERY_HIGH,
                published_at=now - timedelta(minutes=5),
                relevance=0.9,
                persistence=0.8,
                category=cat,
                mode="heuristic",
            )
            res = se.compute([sig], asset, now=now)
            assert res.bias is se.Bias.BULLISH


def test_oil_geopolitics_requires_production_infrastructure_or_shipping_threat():
    # Military cargo / non-oil war headlines must stay NEUTRAL for USOIL
    for neutral_title in (
        "Russia strikes four cargo ships in Black Sea used by Ukraine for military use",
        "Iran and Israel trade border warnings amid military exercises",
        "Middle East ceasefire talks collapse after overnight airstrikes on port infrastructure",
    ):
        assert tm.resolve(neutral_title, NewsCategory.GEOPOLITICS)[Asset.OIL].direction is Direction.NEUTRAL

    # Threats to tankers, Hormuz shipping, pipelines, or crude exports still score USOIL BULLISH
    for bullish_title in (
        "2 More Oil Tankers Attacked Near Strait of Hormuz",
        "Drone strikes hit Saudi Aramco oil pipeline and export refinery",
        "US tightens sanctions on Iranian crude exports and shadow-fleet tankers",
    ):
        assert tm.resolve(bullish_title, NewsCategory.GEOPOLITICS)[Asset.OIL].direction is Direction.BULLISH

    # De-escalation explicitly unwinding oil shipping disruption still scores USOIL BEARISH
    assert tm.resolve(
        "Ceasefire eases tensions in Strait of Hormuz as tanker transit resumes",
        NewsCategory.GEOPOLITICS,
    )[Asset.OIL].direction is Direction.BEARISH


def test_gold_and_silver_require_major_new_escalation():
    # Tactical/minor skirmish with market ripple: Gold and Silver remain NEUTRAL
    # Tactical/minor conflict with market spillover: Gold and Silver stay NEUTRAL
    # while USOIL / BTCUSD react to their direct market drivers
    minor_title = "Bitcoin drops 2.2% as Ukraine, Iran strikes send oil toward one-month high"
    resolved = tm.resolve(minor_title, NewsCategory.GEOPOLITICS)
    assert resolved[Asset.GOLD].direction is Direction.NEUTRAL
    assert resolved[Asset.SILVER].direction is Direction.NEUTRAL
    assert resolved[Asset.BITCOIN].direction is Direction.BEARISH
    assert resolved[Asset.OIL].direction is Direction.BULLISH

    # Real major escalation still moves Gold and Silver BULLISH
    major_title = "Airstrikes and military attacks escalate conflict in the Middle East"
    resolved_major = tm.resolve(major_title, NewsCategory.GEOPOLITICS)
    assert resolved_major[Asset.GOLD].direction is Direction.BULLISH
    assert resolved_major[Asset.SILVER].direction is Direction.BULLISH


def test_repeated_reports_on_same_fighting_count_once():
    now = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
    fighting_reports = (
        "Russia launches massive strikes on Ukraine energy grid",
        "Massive Russian missile barrage strikes Kyiv power facilities overnight",
        "Heavy Russian airstrikes widen across Ukrainian energy infrastructure",
    )

    for mode in ("heuristic", "llm"):
        signals = []
        for idx, title in enumerate(fighting_reports):
            sig = build_signal(
                asset=Asset.GOLD,
                title=title,
                direction=Direction.BULLISH,
                strength=ImpactStrength.VERY_HIGH,
                importance=EconomicImportance.VERY_HIGH,
                published_at=now - timedelta(minutes=4 + idx),
                relevance=0.9,
                persistence=0.85,
                category=NewsCategory.GEOPOLITICS,
                cluster_id=f"distinct-cluster-{idx}",
                mode=mode,
            )
            sig.corroboration = 1.45
            signals.append(sig)

        se.clear_bias_history()
        multi = se.compute(signals, Asset.GOLD, now=now)
        se.clear_bias_history()
        single = se.compute([signals[0]], Asset.GOLD, now=now)

        assert multi.contributing_articles == 1
        assert multi.burst_bull == 1
        assert multi.bull_weight == pytest.approx(single.bull_weight)
        assert multi.score == pytest.approx(single.score)


def test_llm_path_enforces_prompt_and_deterministic_geopolitical_guards(monkeypatch):
    prompt_lower = nc.SYSTEM_PROMPT.lower()
    assert "routine battlefield" in prompt_lower
    assert "major new geopolitical escalations" in prompt_lower

    # Suppose the LLM erroneously emits directional calls on a routine battlefield update
    async def fake_routine_llm(_sys, _usr):
        return {
            "category": "Geopolitics",
            "importance": "HIGH",
            "verification": "CONFIRMED",
            "event_title": "Dnipropetrovsk strike",
            "event_summary": "Strike on logistics center.",
            "relevance_score": 0.7,
            "assets": [
                {"asset": "XAUUSD", "direction": "BULLISH", "magnitude": 0.6, "horizon": "session", "priced_in": False, "reason": "War risk", "transmission": "War -> gold"},
                {"asset": "XAGUSD", "direction": "BULLISH", "magnitude": 0.5, "horizon": "session", "priced_in": False, "reason": "War risk", "transmission": "War -> silver"},
                {"asset": "BTCUSD", "direction": "BEARISH", "magnitude": 0.5, "horizon": "session", "priced_in": False, "reason": "Risk-off", "transmission": "War -> btc"},
                {"asset": "EQUITY", "direction": "BEARISH", "magnitude": 0.5, "horizon": "session", "priced_in": False, "reason": "Risk-off", "transmission": "War -> spx"},
                {"asset": "USOIL", "direction": "BULLISH", "magnitude": 0.6, "horizon": "session", "priced_in": False, "reason": "Russia war", "transmission": "War -> oil"},
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_routine_llm)
    routine_res = asyncio.run(
        nc.llm_analyze(
            "Russia strikes logistics center in Ukraine's Dnipropetrovsk region: Russian newswires cite defense ministry"
        )
    )
    assert all(a.direction is Direction.NEUTRAL for a in routine_res.assets)

    # Major escalation with oil shipping threat stays BULLISH for Gold, Silver, and USOIL on LLM path
    async def fake_major_llm(_sys, _usr):
        return {
            "category": "Geopolitics",
            "importance": "VERY_HIGH",
            "verification": "CONFIRMED",
            "event_title": "Hormuz tanker attacks",
            "event_summary": "Tankers attacked near Strait of Hormuz.",
            "relevance_score": 0.95,
            "assets": [
                {"asset": "XAUUSD", "direction": "BULLISH", "magnitude": 0.85, "horizon": "session", "priced_in": False, "reason": "Major escalation", "transmission": "Escalation -> gold"},
                {"asset": "XAGUSD", "direction": "BULLISH", "magnitude": 0.75, "horizon": "session", "priced_in": False, "reason": "Major escalation", "transmission": "Escalation -> silver"},
                {"asset": "USOIL", "direction": "BULLISH", "magnitude": 0.90, "horizon": "session", "priced_in": False, "reason": "Shipping chokepoint", "transmission": "Hormuz -> oil"},
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_major_llm)
    major_res = asyncio.run(nc.llm_analyze("2 More Oil Tankers Attacked Near Strait of Hormuz"))
    by_asset = {a.asset: a.direction for a in major_res.assets}
    assert by_asset == {
        Asset.GOLD: Direction.BULLISH,
        Asset.SILVER: Direction.BULLISH,
        Asset.OIL: Direction.BULLISH,
    }
