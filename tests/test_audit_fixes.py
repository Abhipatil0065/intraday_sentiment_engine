"""Focused tests for the four news-only bias engine changes."""

from __future__ import annotations

from datetime import datetime, timezone

from app.analysis import economic_impact as ei
from app.analysis import sentiment_engine as se
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    ReportKind,
)


def _sig(
    *,
    asset: Asset = Asset.GOLD,
    title: str = "Fed delivers surprise rate hike",
    direction: Direction = Direction.BEARISH,
    strength: ImpactStrength = ImpactStrength.VERY_HIGH,
    importance: EconomicImportance = EconomicImportance.VERY_HIGH,
    relevance: float = 0.90,
    persistence: float = 0.90,
    source_quality: str = "TIER_1_OFFICIAL",
    category: NewsCategory = NewsCategory.CENTRAL_BANK,
    report_kind: ReportKind = ReportKind.ACTUAL,
    now: datetime,
    cluster_id: str = "c1",
) -> se.WeightedSignal:
    return se.WeightedSignal(
        asset=asset,
        title=title,
        direction=direction,
        strength=strength,
        importance=importance,
        published_at=now,
        relevance=relevance,
        persistence=persistence,
        source_quality=source_quality,
        category=category,
        report_kind=report_kind,
        cluster_id=cluster_id,
    )


def test_quality_mult_values():
    assert se.QUALITY_MULT["TIER_1_OFFICIAL"] == 1.00
    assert se.QUALITY_MULT["TIER_2_MAJOR"] == 1.00
    assert se.QUALITY_MULT["TIER_3_CRYPTO"] == 1.00
    assert se.QUALITY_MULT["TIER_4_OTHER"] == 1.00


def test_burst_bonus_disabled():
    now = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)
    titles = [
        "Gold demand weakens in Asia",
        "Dollar strengthens against major peers",
        "Treasury yields rise across curve",
        "Real yields push higher on bond selloff",
        "Metals ETF sees heavy daily outflows",
    ]
    sigs_1 = [
        _sig(now=now, cluster_id="c0", title=titles[0],
             category=NewsCategory.USD_DXY, report_kind=ReportKind.GENERAL)
    ]
    sigs_5 = [
        _sig(now=now, cluster_id=f"c{i}", title=t,
             category=NewsCategory.USD_DXY, report_kind=ReportKind.GENERAL)
        for i, t in enumerate(titles)
    ]
    agg_1 = se._aggregate(sigs_1, now)
    agg_5 = se._aggregate(sigs_5, now)
    assert agg_5["burst_bear"] == 5
    # With burst bonus disabled (1.0x), total bear equals exact sum of individual magnitudes.
    expected = sum(s.magnitude for s in sigs_5)
    assert abs(agg_5["bear"] - expected) < 1e-6
    assert agg_1["burst_bear"] == 1


def test_damped_score_drives_bias():
    se.clear_bias_history()
    now = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)

    # Strong official Tier 1 event triggers directional bias.
    strong = _sig(now=now, source_quality="TIER_1_OFFICIAL", relevance=0.90, persistence=0.90)
    res_strong = se.compute([strong], Asset.GOLD, now=now)
    assert res_strong.bias is se.Bias.BEARISH
    assert abs(res_strong.damped_score) >= se.EPS

    # Single weak/low-quality headline stays NEUTRAL.
    weak = _sig(
        now=now,
        source_quality="TIER_4_OTHER",
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        relevance=0.20,
        persistence=0.20,
        report_kind=ReportKind.GENERAL,
        title="Minor commentary on gold market",
    )
    res_weak = se.compute([weak], Asset.GOLD, now=now)
    assert res_weak.bias is se.Bias.NEUTRAL
    assert res_weak.score == 0.0
    assert res_weak.damped_score == 0.0


def test_weak_tier4_neutral_vs_official_directional():
    se.clear_bias_history()
    now = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)

    a = _sig(
        now=now,
        title="Dollar strengthens against major peers",
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        relevance=0.88,
        persistence=0.70,
        source_quality="TIER_4_OTHER",
        category=NewsCategory.USD_DXY,
        report_kind=ReportKind.GENERAL,
    )
    b = _sig(
        now=now,
        title="Fed delivers surprise rate hike",
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        relevance=0.90,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.CENTRAL_BANK,
        report_kind=ReportKind.ACTUAL,
    )
    res_a = se.compute([a], Asset.GOLD, now=now)
    res_b = se.compute([b], Asset.GOLD, now=now)
    assert res_a.bias is se.Bias.NEUTRAL
    assert res_b.bias is se.Bias.BEARISH


def test_event_profile_includes_oil_and_equity():
    for profile in ei.PROFILES:
        assert Asset.OIL in profile.relevance
        assert Asset.EQUITY in profile.relevance
        assert Asset.OIL in profile.hot_bias
        assert Asset.EQUITY in profile.hot_bias


def test_is_stale_for_llm_skips_old_only():
    from datetime import timedelta
    from app.services import pipeline

    now = datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc)
    fresh = now - timedelta(minutes=30)
    stale = now - timedelta(minutes=180)
    assert pipeline._is_stale_for_llm(fresh, now) is False
    assert pipeline._is_stale_for_llm(stale, now) is True
    assert pipeline._is_stale_for_llm(None, now) is False


def test_mirrored_heuristic_pairs():
    from app.analysis.news_classifier import heuristic_analyze

    pairs = [
        (Asset.GOLD, "Gold ETF sees record inflows", "Gold ETF sees record outflows"),
        (Asset.SILVER, "Silver ETF sees record inflows", "Silver ETF sees record outflows"),
        (Asset.BITCOIN, "SEC approves new crypto framework", "SEC cracks down on crypto exchanges"),
        (Asset.OIL, "OPEC agrees to cut crude oil output", "OPEC agrees to raise crude oil output"),
        (Asset.OIL, "EIA crude inventories drop sharply", "EIA crude inventories build sharply"),
        (Asset.OIL, "Oil demand growth forecast raised", "Oil demand growth forecast cut"),
    ]
    for asset, h1, h2 in pairs:
        a1 = next(a for a in heuristic_analyze(h1, "").assets if a.asset is asset)
        a2 = next(a for a in heuristic_analyze(h2, "").assets if a.asset is asset)
        assert {a1.direction, a2.direction} == {Direction.BULLISH, Direction.BEARISH}, (asset, h1, h2, a1.direction, a2.direction)
        assert a1.strength == a2.strength, (asset, h1, h2, a1.strength, a2.strength)

    # News-only policy: BTC squeeze/liquidation flow events stay zero/neutral.
    for h in ("Bitcoin short squeeze triggers rally", "Bitcoin long liquidation triggers drop"):
        btc = [a for a in heuristic_analyze(h, "").assets if a.asset is Asset.BITCOIN]
        assert not btc or btc[0].direction in (Direction.NEUTRAL, Direction.MIXED)

    # Vague SEC headline must stay LOW/MIXED (not bumped by "sec cracks down").
    vague = next(a for a in heuristic_analyze("SEC comments on crypto industry", "").assets if a.asset is Asset.BITCOIN)
    assert vague.direction in (Direction.MIXED, Direction.NEUTRAL)
    assert vague.strength is ImpactStrength.LOW


def test_heuristic_noise_and_opinion_guards():
    from app.analysis.event_deduplication import normalise_tokens
    from app.analysis.news_classifier import heuristic_analyze

    # No-asset noise headlines
    for h in (
        "iShares Gold ETF daily NAV notice",
        "EUR/GBP Price Analysis: Looking for direction halfway through the range - FXStreet",
        "Currency strength chart shows Yen leading",
    ):
        assert heuristic_analyze(h, "").assets == [], h

    # Opinion / price-analysis cap: max LOW, no direction
    for h in ("Gold Price Analysis: outlook turns cautious", "Why is Bitcoin moving today?"):
        for a in heuristic_analyze(h, "").assets:
            assert a.strength is ImpactStrength.LOW
            assert a.direction in (Direction.MIXED, Direction.NEUTRAL)

    # Publisher suffix dedup
    t1 = normalise_tokens("Roche to invest 200M in Germany after policy reversal - report")
    t2 = normalise_tokens("Roche to invest 200M in Germany after policy reversal - report By Investing.com - Investing.com South Africa")
    assert t1 == t2

    # Real Fed, OPEC, and Bitcoin ETF headlines must still score directionally
    fed = next(a for a in heuristic_analyze("Fed delivers surprise rate hike", "").assets if a.asset is Asset.GOLD)
    opec = next(a for a in heuristic_analyze("OPEC agrees to cut crude oil output", "").assets if a.asset is Asset.OIL)
    btc = next(a for a in heuristic_analyze("Bitcoin ETF sees record inflows", "").assets if a.asset is Asset.BITCOIN)
    assert fed.direction is Direction.BEARISH
    assert opec.direction is Direction.BULLISH
    assert btc.direction is Direction.BULLISH


def test_strict_allowlist_gate():
    from app.analysis.news_classifier import heuristic_analyze

    # Camurus, Anglo copper, Canadian Dollar/BoC, NZD -> no direction
    for h in (
        "Camurus stock falls after FDA rejects acromegaly drug over manufacturing issues",
        "Anglo American suspends Chile copper mine for 10 days over river contamination",
        "Canadian Dollar: Excess supply limits BoC hike prospects - TD Securities",
        "New Zealand Dollar gains against US Dollar despite Middle East risks, Fed hawkish stance",
    ):
        for a in heuristic_analyze(h, "").assets:
            assert a.direction in (Direction.NEUTRAL, Direction.MIXED), (h, a.asset, a.direction)

    # Dollar eases + hawkish Fed -> MIXED
    res = heuristic_analyze("United States Dollar Index eases despite safe-haven demand, Fed hawkish signals", "")
    assert any(a.direction is Direction.MIXED for a in res.assets)
    assert not any(a.direction in (Direction.BULLISH, Direction.BEARISH) for a in res.assets)

    # Non-US FX/CB headline whose body mentions US CPI/payrolls must still get no direction
    boc = heuristic_analyze(
        "Canadian Dollar slips after BoC holds rates",
        "Traders are also watching US CPI and nonfarm payrolls next week.",
    )
    assert not any(a.direction in (Direction.BULLISH, Direction.BEARISH) for a in boc.assets)


def test_why_is_fed_hiking_not_silenced():
    from app.analysis.news_classifier import heuristic_analyze

    res = heuristic_analyze("Why is the Fed hiking rates?", "")
    gold = next((a for a in res.assets if a.asset is Asset.GOLD), None)
    assert gold is not None and gold.direction is Direction.BEARISH


def test_export_controls_do_not_leak_to_silver_or_btc():
    from app.analysis.news_classifier import heuristic_analyze

    for h in (
        "Semiconductor export restrictions weigh on regional equities",
        "Government announces new chip export controls",
    ):
        res = heuristic_analyze(h, "")
        eq = next((a for a in res.assets if a.asset is Asset.EQUITY), None)
        ag = next((a for a in res.assets if a.asset is Asset.SILVER), None)
        bc = next((a for a in res.assets if a.asset is Asset.BITCOIN), None)
        assert eq is not None and eq.direction is Direction.BEARISH
        assert ag is None or ag.direction is not Direction.BULLISH
        assert bc is None or bc.direction is not Direction.BEARISH


def test_round1_general_rules():
    from app.analysis.news_classifier import heuristic_analyze

    # Mining acquisitions and private placements -> no assets
    assert heuristic_analyze("Junior mining firm acquires regional gold mine", "").assets == []
    assert heuristic_analyze("Exploration company closes private placement", "").assets == []

    # Market recap / outlook -> NEUTRAL (not MIXED)
    for h in ("Regional index: stocks advance in quiet session", "Crypto and gold annual outlook for next year"):
        for a in heuristic_analyze(h, "").assets:
            assert a.direction in (Direction.NEUTRAL, Direction.NONE) if hasattr(Direction, "NONE") else a.direction is Direction.NEUTRAL


def test_round2_preprint_supply_and_etf_dedup():
    from datetime import timedelta
    from app.analysis.news_classifier import heuristic_analyze

    # 1. Supply obstacle / long-horizon guard vs real production boost
    obs = next((a for a in heuristic_analyze("Regional oil producers face mammoth task of repairing infrastructure to boost output", "").assets if a.asset is Asset.OIL), None)
    assert obs is None or obs.direction is Direction.NEUTRAL
    opec = next(a for a in heuristic_analyze("OPEC+ to boost crude oil output next month", "").assets if a.asset is Asset.OIL)
    assert opec.direction is Direction.BEARISH

    # 3. Same-day same-direction ETF-flow dedup for BTCUSD (opposite/next-day kept separate)
    now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    e1 = _sig(asset=Asset.BITCOIN, title="Bitcoin ETF sees $500M outflows", direction=Direction.BEARISH,
              category=NewsCategory.BITCOIN_ETF_FLOWS, now=now, cluster_id="e1")
    e2 = _sig(asset=Asset.BITCOIN, title="Spot Bitcoin ETF outflows continue", direction=Direction.BEARISH,
              category=NewsCategory.BITCOIN_ETF_FLOWS, now=now - timedelta(hours=1), cluster_id="e2")
    e3 = _sig(asset=Asset.BITCOIN, title="Bitcoin ETF sees $200M inflows", direction=Direction.BULLISH,
              category=NewsCategory.BITCOIN_ETF_FLOWS, now=now, cluster_id="e3")
    e4 = _sig(asset=Asset.BITCOIN, title="Bitcoin ETF outflows yesterday", direction=Direction.BEARISH,
              category=NewsCategory.BITCOIN_ETF_FLOWS, now=now - timedelta(days=1), cluster_id="e4")
    agg = se._aggregate([e1, e2, e3, e4], now)
    assert agg["used"] == 3  # e1+e2 merged; e3 (opposite) and e4 (prev day) kept


def test_deescalation_and_truce_pass_allowlist_gate():
    from app.analysis.news_classifier import heuristic_analyze
    from app.models.enums import Asset, Direction

    r1 = heuristic_analyze("Major economies agree to trade truce and tariff pause", "")
    eq1 = next((a for a in r1.assets if a.asset is Asset.EQUITY), None)
    assert eq1 is not None and eq1.direction is Direction.BULLISH

    r2 = heuristic_analyze("Warring nations announce ceasefire agreement after peace talks", "")
    eq2 = next((a for a in r2.assets if a.asset is Asset.EQUITY), None)
    assert eq2 is not None and eq2.direction is Direction.BULLISH


def test_tightened_dir_event_rejects_forecasts_listicles_and_fx_pairs():
    from app.analysis.news_classifier import heuristic_analyze
    from app.models.enums import Asset, Direction

    r_list = heuristic_analyze("Top 5 dividend stocks that may collapse this quarter", "")
    for a in r_list.assets:
        assert a.direction not in (Direction.BULLISH, Direction.BEARISH)

    r_fx = heuristic_analyze("GBP/USD Elliott Wave forecast: another decline ahead?", "")
    for a in r_fx.assets:
        if a.asset in (Asset.GOLD, Asset.SILVER, Asset.BITCOIN):
            assert a.direction not in (Direction.BULLISH, Direction.BEARISH)

    r_price = heuristic_analyze("Acme Mining Inc perpetual futures stock price today", "")
    for a in r_price.assets:
        assert a.direction not in (Direction.BULLISH, Direction.BEARISH)


def test_non_us_release_reduced_and_flat_reaction_neutral():
    from app.analysis.news_classifier import heuristic_analyze
    from app.models.enums import Asset, Direction

    r_non_us = heuristic_analyze("Belgium GDP QoQ Actual 0.7% (Forecast 0.6%, Previous 0.5%)", "")
    gold_non_us = next((a for a in r_non_us.assets if a.asset is Asset.GOLD), None)
    if gold_non_us is not None:
        assert gold_non_us.relevance <= 0.35

    r_flat = heuristic_analyze("Rate futures little changed after economic data", "")
    for a in r_flat.assets:
        assert a.direction not in (Direction.BULLISH, Direction.BEARISH)

