"""Tests for negation, reversed expectations, denied rumours, corrections/retractions, and rumour/modal low weights."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.analysis import news_classifier as nc
from app.analysis import sentiment_engine as se
from app.analysis import text_quality as tq
from app.analysis import transmission_map as tm
from app.analysis.cue_rules import detect_category, detect_direction, detect_verification
from app.analysis.event_clustering import cluster_signals
from app.analysis.signal_factory import build_signal
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    Verification,
)

NOW = datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc)


def _kw_dir(headline: str, asset: Asset) -> Direction:
    cat = detect_category(headline)
    return tm.resolve(headline, cat)[asset].direction


# ---------------------------------------------------------------------------
# 1. Reversed expectations ("rate cut hopes fade", "ceasefire talks collapse")
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "headline,expected",
    [
        (
            "Rate cut hopes fade on sticky US inflation",
            {
                Asset.GOLD: Direction.BEARISH,
                Asset.SILVER: Direction.BEARISH,
                Asset.BITCOIN: Direction.BEARISH,
                Asset.EQUITY: Direction.BEARISH,
                Asset.OIL: Direction.NEUTRAL,
            },
        ),
        (
            "Hopes of a Fed rate cut fade after hawkish remarks",
            {
                Asset.GOLD: Direction.BEARISH,
                Asset.SILVER: Direction.BEARISH,
                Asset.BITCOIN: Direction.BEARISH,
                Asset.EQUITY: Direction.BEARISH,
                Asset.OIL: Direction.NEUTRAL,
            },
        ),
        (
            "Fed rate hike hopes fade as core inflation cools",
            {
                Asset.GOLD: Direction.BULLISH,
                Asset.SILVER: Direction.BULLISH,
                Asset.BITCOIN: Direction.BULLISH,
                Asset.EQUITY: Direction.BULLISH,
                Asset.OIL: Direction.NEUTRAL,
            },
        ),
        (
            "Ceasefire talks collapse in Middle East as fighting resumes",
            {
                Asset.GOLD: Direction.BULLISH,
                Asset.SILVER: Direction.BULLISH,
                Asset.EQUITY: Direction.BEARISH,
            },
        ),
        (
            "Middle East ceasefire talks collapse as missile strikes threaten Red Sea oil tankers",
            {
                Asset.GOLD: Direction.BULLISH,
                Asset.SILVER: Direction.BULLISH,
                Asset.OIL: Direction.BULLISH,
                Asset.EQUITY: Direction.BEARISH,
            },
        ),
        (
            "China stimulus hopes fade as Beijing delays fiscal support",
            {
                Asset.SILVER: Direction.BEARISH,
                Asset.OIL: Direction.BEARISH,
                Asset.EQUITY: Direction.BEARISH,
            },
        ),
        (
            "OPEC+ output cut deal collapses as members pump above quotas",
            {
                Asset.OIL: Direction.BEARISH,
            },
        ),
        (
            "Spot Bitcoin ETF approval hopes fade after SEC objections",
            {
                Asset.BITCOIN: Direction.BEARISH,
            },
        ),
    ],
)
def test_reversed_expectations_score_actual_meaning_not_keyword(
    headline: str, expected: dict[Asset, Direction]
):
    for asset, want in expected.items():
        got = _kw_dir(headline, asset)
        assert got is want, f"{headline!r} -> {asset.value}: expected {want.value}, got {got.value}"


def test_rate_cut_hopes_fade_neutralises_dovish_and_negation_applies():
    headline = "Rate cut hopes fade on sticky inflation"
    assert tq.negation_applies(headline) is True
    cat = detect_category(headline)
    events = tm.detect_event_types(headline, cat)
    assert tm.EventType.DOVISH_POLICY not in events
    assert tm.EventType.HAWKISH_POLICY in events


def test_ceasefire_collapse_never_emits_deescalation():
    headline = "Ceasefire talks collapse in Middle East"
    cat = detect_category(headline)
    events = tm.detect_event_types(headline, cat)
    assert tm.EventType.GEOPOLITICAL_DEESCALATION not in events
    assert tm.EventType.GEOPOLITICAL_RISK in events


# ---------------------------------------------------------------------------
# 2. Self-denials (party denying its own plan or a rumour about itself) -> NEUTRAL
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "headline",
    [
        "Fed denies report it plans emergency rate cut",
        "Fed officials deny report they are considering an emergency inter-meeting cut",
        "OPEC denies rumour of emergency crude output cut",
        "Binance denies report of customer withdrawal freeze",
        "Treasury refutes rumour of major US bank collapse",
        "SEC denies false report of spot Bitcoin ETF ban",
    ],
)
def test_denied_rumour_or_report_is_neutral_everywhere_keyword_and_llm(
    headline: str, monkeypatch
):
    assert tq.is_disputed_event(headline) is False
    assert tq.is_denied_report(headline) is True
    # Keyword path
    assert detect_direction(headline) is Direction.NEUTRAL
    for asset in Asset:
        assert _kw_dir(headline, asset) is Direction.NEUTRAL, (
            f"Denied rumour {headline!r} must be NEUTRAL for {asset.value}"
        )

    h = nc.heuristic_analyze(headline)
    for impact in h.assets:
        assert impact.direction is Direction.NEUTRAL

    # LLM path guard even if the model mistakenly echoes a directional keyword
    async def fake_llm(_sys, _usr):
        return {
            "category": "Geopolitics",
            "importance": "HIGH",
            "verification": "CONFIRMED",
            "event_title": headline,
            "event_summary": headline,
            "relevance_score": 0.9,
            "assets": [
                {
                    "asset": a.value,
                    "direction": "BULLISH",
                    "magnitude": 0.85,
                    "horizon": "session",
                    "priced_in": False,
                    "reason": "Test noisy LLM echo before guard",
                    "transmission": "Test -> Asset",
                }
                for a in Asset
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_llm)
    res = asyncio.run(nc.llm_analyze(headline))
    for impact in res.assets:
        assert impact.direction is Direction.NEUTRAL, (
            f"LLM path for denied report {headline!r} must enforce NEUTRAL for {impact.asset.value}"
        )


def test_legitimate_non_denial_headline_from_db_unaffected():
    # Real DB headline (id 69678) has "Rejects" in a tax plea context, not a denied rumour.
    assert not tq.is_denied_report("India Court Rejects Volkswagen's Plea in $1.2 Billion Tax Case")
    # Real policy stance still scores normally
    assert _kw_dir("Fed cuts rates by 50bp in surprise easing move", Asset.GOLD) is Direction.BULLISH


# ---------------------------------------------------------------------------
# 3. Corrections & retractions replace the original story (never both count)
# ---------------------------------------------------------------------------
def test_correction_replaces_original_story_across_assets():
    # Oil correction: original cut vs corrected unchanged
    orig_oil = build_signal(
        asset=Asset.OIL,
        title="OPEC agrees 2M bpd crude oil output cut for next quarter",
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=25),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.OIL_ENERGY,
        event_key="ev_opec_1",
    )
    corr_oil = build_signal(
        asset=Asset.OIL,
        title="CORRECTED: OPEC keeps crude oil output unchanged, no cut agreed",
        direction=Direction.BEARISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.OIL_ENERGY,
        event_key="ev_opec_corr",
    )
    surviving = cluster_signals([orig_oil, corr_oil], window_hours=1.0)
    assert len(surviving) == 1
    assert surviving[0].title == corr_oil.title
    oil_bias = se.compute(surviving, Asset.OIL, now=NOW)
    se.clear_bias_history()
    assert oil_bias.bias is se.Bias.BEARISH


def test_retraction_cancels_original_story_across_all_assets():
    # Multi-asset story later retracted -> original MUST vanish even on assets retraction is NEUTRAL on
    titles_orig = "Missile attacks sink five tankers in Strait of Hormuz"
    retraction_title = "RETRACTED: Report of missile attacks on tankers in Strait of Hormuz withdrawn"

    orig_signals = [
        build_signal(
            asset=asset,
            title=titles_orig,
            direction=Direction.BEARISH if asset is Asset.EQUITY else Direction.BULLISH,
            strength=ImpactStrength.VERY_HIGH,
            importance=EconomicImportance.VERY_HIGH,
            published_at=NOW - timedelta(minutes=20),
            relevance=0.95,
            persistence=0.90,
            source_quality="TIER_1_OFFICIAL",
            category=NewsCategory.GEOPOLITICS,
            event_key="ev_hormuz_orig",
        )
        for asset in (Asset.GOLD, Asset.SILVER, Asset.OIL, Asset.EQUITY)
    ]
    retraction_sig = build_signal(
        asset=Asset.OIL,
        title=retraction_title,
        direction=Direction.NEUTRAL,
        strength=ImpactStrength.LOW,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=2),
        relevance=0.95,
        persistence=0.5,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
        event_key="ev_hormuz_retr",
    )

    from app.analysis.event_clustering import supersede_corrected_signals

    surviving = supersede_corrected_signals(orig_signals + [retraction_sig])
    assert all(s.title != titles_orig for s in surviving)
    for asset in (Asset.GOLD, Asset.SILVER, Asset.OIL, Asset.EQUITY):
        res = se.compute([s for s in surviving if s.asset is asset], asset, now=NOW)
        se.clear_bias_history()
        assert res.bias is se.Bias.NEUTRAL


def test_bitcoin_etf_correction_replaces_false_approval():
    orig_btc = build_signal(
        asset=Asset.BITCOIN,
        title="SEC approves spot Bitcoin ETF",
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=15),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.BITCOIN_ETF_FLOWS,
    )
    corr_btc = build_signal(
        asset=Asset.BITCOIN,
        title="CORRECTION: SEC has not approved spot Bitcoin ETF, account compromised",
        direction=Direction.BEARISH,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=3),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.BITCOIN_ETF_FLOWS,
    )
    surviving = cluster_signals([orig_btc, corr_btc], window_hours=1.0)
    assert len(surviving) == 1
    assert surviving[0].title == corr_btc.title


# ---------------------------------------------------------------------------
# 4. Rumours and "may" / "could" headlines stay low weight across all 5 assets
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "asset,confirmed_title,hedged_title,direction",
    [
        (
            Asset.GOLD,
            "Fed cuts rates by 25bp in surprise policy pivot",
            "Fed may cut rates by 25bp, sources say",
            Direction.BULLISH,
        ),
        (
            Asset.SILVER,
            "China announces major industrial stimulus package",
            "China could announce industrial stimulus, sources say",
            Direction.BULLISH,
        ),
        (
            Asset.BITCOIN,
            "SEC approves spot Bitcoin ETF applications",
            "Rumour: SEC might approve spot Bitcoin ETF soon",
            Direction.BULLISH,
        ),
        (
            Asset.OIL,
            "OPEC+ agrees to boost crude output by 500k bpd",
            "OPEC+ could boost crude output by 500k bpd",
            Direction.BEARISH,
        ),
        (
            Asset.EQUITY,
            "British Pound: Narrower BoE hike majority confirmed",
            # Real DB headline id 69627:
            "British Pound: Narrower BoE hike majority could weigh on Sterling - BBH - FXStreet",
            Direction.BEARISH,
        ),
    ],
)
def test_rumours_and_may_could_headlines_stay_low_weight(
    asset: Asset, confirmed_title: str, hedged_title: str, direction: Direction
):
    confirmed = build_signal(
        asset=asset,
        title=confirmed_title,
        direction=direction,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.9,
        persistence=0.8,
        source_quality="TIER_1_OFFICIAL",
        category=detect_category(confirmed_title),
    )
    hedged = build_signal(
        asset=asset,
        title=hedged_title,
        direction=direction,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.9,
        persistence=0.8,
        source_quality="TIER_1_OFFICIAL",
        category=detect_category(hedged_title),
    )
    w_conf = se._signal_weight(confirmed, NOW)
    w_hedged = se._signal_weight(hedged, NOW)
    assert w_conf > 0.0
    assert w_hedged > 0.0
    assert w_hedged <= w_conf * 0.55, (
        f"{hedged_title!r} weight {w_hedged:.4f} should be <= 55% of confirmed {w_conf:.4f}"
    )


def test_real_db_may_headline_is_unverified_and_month_may_stays_confirmed():
    # Real DB headline id 69211 / 68903:
    assert detect_verification("Fed's Warsh may not be able to avoid the Cook case much longer") is Verification.UNVERIFIED
    assert detect_verification("Trump on Iran war: we may go offensive") is Verification.UNVERIFIED
    # Month "May" remains CONFIRMED:
    assert detect_verification("May CPI rises to 3.4%") is Verification.CONFIRMED


# ---------------------------------------------------------------------------
# 5. Disputed attacks / supply disruptions: UNVERIFIED, low weight (not zero),
#    marked 'disputed' on headlines; confirm promotes, retract removes.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "headline",
    [
        # Real headline from live DB (news_article id 68996 / 69244):
        "Iran says mines hit five tankers in Strait of Hormuz, US denies any ships hit - Reuters",
        "Houthi rebels claim drone strike hit Red Sea oil tanker; US Navy denies attack",
        "US denies Iranian claim that mines hit commercial tankers in Strait of Hormuz",
        "Armed group claims pipeline sabotage cut oil exports, state oil firm denies disruption",
    ],
)
def test_disputed_attack_or_disruption_is_unverified_and_low_weight_not_zero(
    headline: str, monkeypatch
):
    assert tq.is_disputed_event(headline) is True
    assert tq.is_denied_report(headline) is False
    assert detect_verification(headline) is Verification.UNVERIFIED

    # Keyword path scores USOIL BULLISH (not NEUTRAL)
    assert _kw_dir(headline, Asset.OIL) is Direction.BULLISH

    confirmed_ref = build_signal(
        asset=Asset.OIL,
        title="UKMTO confirms missile strike hit commercial oil tanker in Red Sea",
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    disputed_sig = build_signal(
        asset=Asset.OIL,
        title=headline,
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    w_conf = se._signal_weight(confirmed_ref, NOW)
    w_disp = se._signal_weight(disputed_sig, NOW)
    assert 0.0 < w_disp <= w_conf * 0.45

    # Even as a sole standing signal, it scores at low weight rather than zero/NEUTRAL
    standalone = se.compute([disputed_sig], Asset.OIL, now=NOW)
    se.clear_bias_history()
    assert standalone.bias is se.Bias.BULLISH
    assert standalone.score > 0.0

    # LLM path keeps UNVERIFIED and scores directionally even if raw model said NEUTRAL
    async def fake_llm(_sys, _usr):
        return {
            "category": "Oil/Energy",
            "importance": "HIGH",
            "verification": "CONFIRMED",
            "event_title": headline,
            "event_summary": headline,
            "relevance_score": 0.9,
            "assets": [
                {
                    "asset": "USOIL",
                    "direction": "NEUTRAL",
                    "magnitude": 0.0,
                    "horizon": "session",
                    "priced_in": False,
                    "reason": "Neutral echo",
                    "transmission": "None",
                }
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_llm)
    llm_res = asyncio.run(nc.llm_analyze(headline))
    assert llm_res.verification is Verification.UNVERIFIED
    oil_llm = next(a for a in llm_res.assets if a.asset is Asset.OIL)
    assert oil_llm.direction is Direction.BULLISH


def test_disputed_event_later_confirmed_scores_fully_and_retracted_removes_it():
    from app import database as dbmod
    from app.main import app
    from app.models.db_models import AssetImpact, NewsArticle
    from fastapi.testclient import TestClient

    disp_title = "Iran says mines hit five tankers in Strait of Hormuz, US denies any ships hit - Reuters"
    conf_title = "UKMTO confirms mines hit five tankers in Strait of Hormuz"
    retr_title = "Iran withdraws claim that mines hit five tankers in Strait of Hormuz"

    disp_sig = build_signal(
        asset=Asset.OIL,
        title=disp_title,
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=20),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    conf_sig = build_signal(
        asset=Asset.OIL,
        title=conf_title,
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        published_at=NOW - timedelta(minutes=5),
        relevance=0.95,
        persistence=0.90,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    # Disputed alone -> low weight
    w_disp_only = se._signal_weight(disp_sig, NOW)
    # When confirmed later -> disputed copy is replaced by confirmed (full weight, not double-counted)
    confirmed_surviving = cluster_signals([disp_sig, conf_sig], window_hours=1.0)
    assert len(confirmed_surviving) == 1
    assert confirmed_surviving[0].title == conf_title
    w_conf_final = se._signal_weight(confirmed_surviving[0], NOW)
    assert w_conf_final >= w_disp_only * 2.5

    # When retracted later -> disputed story removed cleanly (NEUTRAL / 0 weight)
    retr_ana = nc.heuristic_analyze(retr_title)
    assert all(a.direction is Direction.NEUTRAL for a in retr_ana.assets)
    retr_sig = build_signal(
        asset=Asset.OIL,
        title=retr_title,
        direction=Direction.NEUTRAL,
        strength=ImpactStrength.LOW,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=2),
        relevance=0.95,
        persistence=0.5,
        source_quality="TIER_1_OFFICIAL",
        category=NewsCategory.GEOPOLITICS,
    )
    retr_surviving = cluster_signals([disp_sig, retr_sig], window_hours=1.0)
    assert all(s.title != disp_title for s in retr_surviving)
    net = se.compute(retr_surviving, Asset.OIL, now=NOW)
    se.clear_bias_history()
    assert net.bias is se.Bias.NEUTRAL

    # Dashboard /api/news + HTML shows "disputed" badge and drops retracted articles
    now_live = datetime.now(timezone.utc)
    with dbmod.session_scope() as s:
        art_disp = NewsArticle(
            guid="feed_disputed_1",
            source="Reuters",
            source_quality="TIER_1_OFFICIAL",
            url="https://example.com/d1",
            title=disp_title,
            published_at_utc=now_live - timedelta(minutes=10),
            is_today=True,
            category="Geopolitics",
            importance="VERY_HIGH",
            report_kind="GENERAL",
            verification="UNVERIFIED",
            relevance_score=0.95,
            analysis_mode="llm",
        )
        s.add(art_disp)
        s.flush()
        s.add(AssetImpact(
            article_id=art_disp.id,
            asset="USOIL",
            direction="BULLISH",
            strength="VERY_HIGH",
            relevance=0.95,
            persistence=0.9,
            reason="Disputed tanker strike",
        ))
    client = TestClient(app)
    feed_before = client.get("/api/news").json()["items"]
    assert len(feed_before) == 1
    assert feed_before[0]["disputed"] is True
    assert feed_before[0]["verification"] == "UNVERIFIED"
    assert "disputed" in client.get("/").text.lower()

    # Adding a retraction hides the disputed original from the headline feed
    with dbmod.session_scope() as s:
        art_retr = NewsArticle(
            guid="feed_disputed_retr_1",
            source="Reuters",
            source_quality="TIER_1_OFFICIAL",
            url="https://example.com/d1r",
            title=retr_title,
            published_at_utc=now_live - timedelta(minutes=1),
            is_today=True,
            category="Geopolitics",
            importance="HIGH",
            report_kind="GENERAL",
            verification="UNVERIFIED",
            relevance_score=0.9,
            analysis_mode="heuristic",
        )
        s.add(art_retr)
    feed_after = client.get("/api/news").json()["items"]
    assert all(it["title"] != disp_title for it in feed_after)
