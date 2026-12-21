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
    assert se.QUALITY_MULT["TIER_2_MAJOR"] == 0.90
    assert se.QUALITY_MULT["TIER_3_CRYPTO"] == 0.75
    assert se.QUALITY_MULT["TIER_4_OTHER"] == 0.60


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
