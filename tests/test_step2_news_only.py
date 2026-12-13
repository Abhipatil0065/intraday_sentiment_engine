"""Step 2 failing-first TDD tests: remove all price-derived and market-flow inputs.

Covers:
1. Pure price moves, ratios, VIX, chart/technical levels, and options/futures
   positioning produce NEUTRAL / empty events and exact 0.0 weight.
2. Headlines with BOTH a price move AND a news cause ignore the price move and
   score ONLY the news cause (even when the price verb opposes the news).
3. All 10 liquidation, whale, exchange-flow, and stablecoin mint/redeem events
   are removed from direction scoring, while hacks, exchange failures,
   withdrawal freezes, depegs, and ETF flows continue to score.
4. LLM SYSTEM_PROMPT and llm_analyze enforce news-only rules without price or
   flow inputs while preserving causal news inside price/forecast headlines.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from app.analysis import cue_rules as cr
from app.analysis import news_classifier as nc
from app.analysis import sentiment_engine as se
from app.analysis import text_quality as tq
from app.analysis import transmission_map as tm
from app.analysis.cue_rules import detect_category, detect_direction
from app.analysis.signal_factory import build_signal
from app.models.enums import Asset, Direction, EconomicImportance, ImpactStrength, NewsCategory
from tests.fixed_clock import FIXED_NOW as NOW


def _weight(title: str, asset: Asset = Asset.GOLD, direction: Direction = Direction.BULLISH) -> float:
    cat = detect_category(title)
    sig = build_signal(
        asset=asset,
        title=title,
        direction=direction,
        strength=ImpactStrength.HIGH,
        importance=EconomicImportance.HIGH,
        published_at=NOW - timedelta(minutes=10),
        relevance=0.9,
        persistence=0.7,
        category=cat,
    )
    return se._signal_weight(sig, NOW)


# ---------------------------------------------------------------------------
# 1. Pure price recaps -> weight must be exact 0.0 and direction NEUTRAL
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title,asset",
    [
        ("Gold plunges 2.5% in thin Asian liquidity with no fresh catalyst", Asset.GOLD),
        ("Gold plunges 2% in early trade", Asset.GOLD),
        ("Silver price today: broadly unchanged on December 11", Asset.SILVER),
        ("US stock markets tumble", Asset.EQUITY),
        ("9 Of 11 Sectors Rise Monday As Cyclicals Lead", Asset.EQUITY),
        ("Brent crude futures settle at $84.77/bbl, down $5.41, 6%.", Asset.OIL),
        ("Bitcoin surges to 64000", Asset.BITCOIN),
    ],
)
def test_pure_price_recap_scores_neutral_and_zero_weight(title: str, asset: Asset):
    cat = detect_category(title)
    resolved = tm.resolve(title, cat)
    assert resolved[asset].direction is Direction.NEUTRAL
    assert resolved[asset].sign == 0
    assert resolved[asset].magnitude == 0.0

    # Price-recap multiplier & final weight must be EXACTLY 0.0 (not 0.05)
    assert tq.directional_multiplier(title) == 0.0
    assert _weight(title, asset, Direction.BEARISH) == 0.0


# ---------------------------------------------------------------------------
# 2. Ratios, VIX, chart/technical levels, options/futures positioning removed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title,asset",
    [
        ("Gold-to-silver ratio hits record above 90 as silver lags gold", Asset.SILVER),
        ("Gold/Silver Ratio History: Charts & Historical Data - Kitco", Asset.SILVER),
        ("VIX spikes 25% as fear gauge surges", Asset.EQUITY),
        ("VIX falls as volatility eases across markets", Asset.EQUITY),
        ("Crypto Fear & Greed Index: 5/100 - Extreme Fear", Asset.BITCOIN),
        ("XAU/USD price outlook: Gold Spot /US Dollar rebounds from 100% Arc - Potential decline toward 3,575", Asset.GOLD),
        ("Silver Price Forecast: Sellers eye bearish flag breakdown on 4-hour chart", Asset.SILVER),
        ("Silver Price Forecast: XAG/USD attempts to form a base above 200-week SMA", Asset.SILVER),
        ("S&P 500 VWAP reclaim sets opening range break", Asset.EQUITY),
        ("0DTE gamma squeeze hits SPX call wall near max pain", Asset.EQUITY),
        ("Bitcoin funding rate spikes as open interest surges on perpetuals", Asset.BITCOIN),
        ("Gold short squeeze lifts COMEX futures as gold open interest surges", Asset.GOLD),
    ],
)
def test_price_derived_signals_ratios_vix_charts_options_do_not_score(title: str, asset: Asset):
    cat = detect_category(title)
    events = [e.value for e in tm.detect_event_types(title, cat)]
    for forbidden in (
        "STOCK_RALLY", "STOCK_PLUNGE", "VIX_SPIKE", "VIX_COMPRESSION",
        "GOLD_SILVER_RATIO_HIGH", "GOLD_SILVER_RATIO_LOW",
        "BTC_FUNDING_RATE_SPIKE", "BTC_FUNDING_RATE_RESET",
        "BTC_OPEN_INTEREST_SURGE", "BTC_OPEN_INTEREST_DROP", "BTC_SHORT_SQUEEZE",
        "GOLD_FUNDING_RATE_SPIKE", "GOLD_FUNDING_RATE_RESET",
        "GOLD_OPEN_INTEREST_SURGE", "GOLD_OPEN_INTEREST_DROP", "GOLD_SHORT_SQUEEZE",
    ):
        assert forbidden not in events
    resolved = tm.resolve(title, cat)
    assert resolved[asset].direction is Direction.NEUTRAL
    assert _weight(title, asset, Direction.BULLISH) == 0.0


def test_cue_rules_removed_options_vwap_derivatives_cues():
    all_cues = {c for c, _ in cr.BULLISH_CUES + cr.BEARISH_CUES}
    removed = {
        "0dte", "zero dte", "gamma squeeze", "call wall", "put wall",
        "vwap reclaim", "above vwap", "vwap reject", "below vwap",
        "opening drive", "opening range break", "max pain", "pin risk",
        "call buying", "put buying", "funding rate reset", "funding rate spike",
        "open interest surge", "open interest drop", "oi surge", "oi drop",
        "short squeeze", "gold short squeeze",
    }
    assert all_cues & removed == set()


# ---------------------------------------------------------------------------
# 3. Price move + news cause MUST score the news cause only
# ---------------------------------------------------------------------------
def test_price_move_plus_news_cause_scores_the_cause():
    cases = [
        ("Gold rises as Fed signals cut", Asset.GOLD, Direction.BULLISH),
        # Contradictory price move MUST NOT override the fundamental news cause
        ("Gold falls 2% as Fed signals surprise rate cut", Asset.GOLD, Direction.BULLISH),
        ("Gold rises 1.5% as Fed announces surprise rate hike", Asset.GOLD, Direction.BEARISH),
        ("Silver Price Forecast: XAG/USD bounces back strongly as US Dollar retreats", Asset.SILVER, Direction.BULLISH),
        ("Gold rises as dollar, yields dip amid stock market selloff", Asset.GOLD, Direction.BULLISH),
        ("Bitcoin drops 2% after SEC files enforcement lawsuit", Asset.BITCOIN, Direction.BEARISH),
    ]
    for title, asset, exp_dir in cases:
        cat = detect_category(title)
        res = tm.resolve(title, cat)
        assert res[asset].direction is exp_dir, f"{title}: got {res[asset]}"
        assert tq.directional_multiplier(title) == 1.0
        assert _weight(title, asset, exp_dir) > 0.0


def test_equity_detect_direction_ignores_stock_price_verbs_when_news_present():
    # "Stocks tumble" must not override "Fed announces surprise rate cut"
    d = detect_direction("Stocks tumble as Fed announces surprise rate cut", equity=True)
    assert d is Direction.BULLISH


# ---------------------------------------------------------------------------
# 4. Liquidation, whale, exchange-flow, and stablecoin mint/redeem REMOVED;
#    hacks, exchange failures, withdrawal freezes, depegs, ETF flows KEPT
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title,asset,forbidden_event",
    [
        ("Longs liquidated in $500M crypto cascade", Asset.BITCOIN, "CRYPTO_LIQUIDATION"),
        ("Bitcoin long liquidations hit $300M", Asset.BITCOIN, "BTC_LONG_LIQUIDATION"),
        ("Gold long liquidations hit COMEX futures", Asset.GOLD, "GOLD_LONG_LIQUIDATION"),
        ("Whale alert: 10,000 BTC whale transfer spotted", Asset.BITCOIN, "BTC_WHALE_ALERT"),
        ("Bitcoin exchange inflow accelerates on Coinbase", Asset.BITCOIN, "BTC_EXCHANGE_INFLOW"),
        ("Bitcoin exchange outflow accelerates as coins leave Coinbase", Asset.BITCOIN, "BTC_EXCHANGE_OUTFLOW"),
        ("Gold exchange inflow builds in COMEX vaults", Asset.GOLD, "GOLD_EXCHANGE_INFLOW"),
        ("Gold exchange outflow accelerates from COMEX vaults", Asset.GOLD, "GOLD_EXCHANGE_OUTFLOW"),
        ("Bitcoin liquidity rises on USDT mint and stablecoin mint", Asset.BITCOIN, "BTC_STABLECOIN_MINT"),
        ("Stablecoin redemption rises on USDT redemption", Asset.BITCOIN, "BTC_STABLECOIN_REDEEM"),
    ],
)
def test_removed_market_flow_events_score_neutral_and_zero_weight(
    title: str, asset: Asset, forbidden_event: str
):
    cat = detect_category(title)
    events = {e.value for e in tm.detect_event_types(title, cat)}
    assert forbidden_event not in events
    resolved = tm.resolve(title, cat)
    assert resolved[asset].direction is Direction.NEUTRAL
    assert resolved[asset].sign == 0
    assert resolved[asset].magnitude == 0.0
    assert tq.directional_multiplier(title) == 0.0
    assert _weight(title, asset, Direction.BEARISH) == 0.0


def test_cue_rules_removed_market_flow_cues():
    all_cues = {c for c, _ in cr.BULLISH_CUES + cr.BEARISH_CUES}
    removed = {
        "liquidation", "liquidated", "long liquidation", "longs liquidated",
        "exchange inflow", "exchange outflow", "whale deposit", "whale withdrawal",
        "stablecoin mint", "tether mint", "usdt mint",
        "stablecoin redemption", "tether redemption",
        "gold long liquidation", "gold longs liquidated",
        "gold exchange inflow", "gold inflow", "gold exchange outflow", "gold outflow",
    }
    assert all_cues & removed == set()


@pytest.mark.parametrize(
    "title,expected_event",
    [
        ("Major crypto exchange hacked as $200M drained", "CRYPTO_HACK"),
        ("Crypto exchange files for bankruptcy after sudden failure", "CRYPTO_HACK"),
        ("Crypto exchange freezes customer withdrawals amid insolvency probe", "CRYPTO_HACK"),
        ("Major stablecoin depegs from dollar parity on reserve doubts", "CRYPTO_HACK"),
    ],
)
def test_hacks_exchange_failures_withdrawal_freezes_and_depegs_still_score(
    title: str, expected_event: str
):
    cat = detect_category(title)
    events = {e.value for e in tm.detect_event_types(title, cat)}
    assert expected_event in events
    res = tm.resolve(title, cat)
    assert res[Asset.BITCOIN].direction is Direction.BEARISH
    assert tq.directional_multiplier(title) == 1.0
    assert _weight(title, Asset.BITCOIN, Direction.BEARISH) > 0.0


@pytest.mark.parametrize(
    "title,asset,exp_dir,exp_event",
    [
        ("Spot Bitcoin ETFs record largest daily inflows since launch", Asset.BITCOIN, Direction.BULLISH, "BTC_ETF_FLOW"),
        ("Spot Bitcoin ETFs suffer heavy daily outflows", Asset.BITCOIN, Direction.BEARISH, "BTC_ETF_FLOW"),
        ("GLD sees strong gold ETF inflows this week", Asset.GOLD, Direction.BULLISH, "GOLD_ETF_FLOW_IN"),
        ("Gold ETF outflows accelerate on GLD redemptions", Asset.GOLD, Direction.BEARISH, "GOLD_ETF_FLOW_OUT"),
    ],
)
def test_etf_flows_unaffected_after_flow_removal(
    title: str, asset: Asset, exp_dir: Direction, exp_event: str
):
    cat = detect_category(title)
    assert exp_event in {e.value for e in tm.detect_event_types(title, cat)}
    res = tm.resolve(title, cat)
    assert res[asset].direction is exp_dir
    assert _weight(title, asset, exp_dir) > 0.0


def test_news_cause_survives_price_mention_for_demand_geopolitics_and_forecasts():
    # R050 class: retail/institutional demand returning with a price mention
    r050 = "Bitcoin surges to 64000 as retail demand returns"
    res_50 = tm.resolve(r050, detect_category(r050))
    assert res_50[Asset.BITCOIN].direction is Direction.BULLISH
    assert tq.directional_multiplier(r050) == 1.0
    assert _weight(r050, Asset.BITCOIN, Direction.BULLISH) > 0.0

    # R094 class: geopolitical tensions + stronger USD -> GOLD net bullish from GEOPOLITICAL_RISK
    r094 = "Geopolitical tensions push gold higher as dollar strengthens"
    ev_94 = {e.value for e in tm.detect_event_types(r094, detect_category(r094))}
    assert {"GEOPOLITICAL_RISK", "STRONG_USD"} <= ev_94
    assert tm.resolve(r094, detect_category(r094))[Asset.GOLD].direction is Direction.BULLISH

    # R032 class: military strikes survive price drop mention -> BTC BEARISH
    r032 = "Bitcoin drops 2.2% as Ukraine, Iran strikes send oil toward one-month high"
    ev_32 = {e.value for e in tm.detect_event_types(r032, detect_category(r032))}
    assert "GEOPOLITICAL_RISK" in ev_32
    assert tm.resolve(r032, detect_category(r032))[Asset.BITCOIN].direction is Direction.BEARISH
    assert tq.directional_multiplier(r032) == 1.0

    # R093 regression guard: "tensions ease" must NOT trigger GEOPOLITICAL_RISK
    r093 = "Full ceasefire declared, tensions ease across the border"
    ev_93 = {e.value for e in tm.detect_event_types(r093, detect_category(r093))}
    assert "GEOPOLITICAL_DEESCALATION" in ev_93
    assert "GEOPOLITICAL_RISK" not in ev_93

    # R027 class: price forecast wrapper must not hide ceasefire cause or invent USD
    r027 = "Silver Price Forecast: XAG/USD holds gains near $61 amid Russia-Ukraine ceasefire"
    ev_27 = [e.value for e in tm.detect_event_types(r027, detect_category(r027))]
    assert ev_27 == ["GEOPOLITICAL_DEESCALATION"]
    assert tq.directional_multiplier(r027) == 1.0
    assert nc.heuristic_analyze(r027).assets


def test_system_prompt_excludes_removed_flows_and_preserves_forecast_causes():
    prompt = nc.SYSTEM_PROMPT.lower()
    assert "liquidations, on-chain" not in prompt
    assert "exchange inflows" in prompt or "whale alerts" in prompt
    assert "price forecast" in prompt or "outlook" in prompt


@pytest.mark.parametrize(
    "title",
    [
        "Union labour strike stalls port cargo operations",
        "Union labour strikes stall port cargo operations",
        "Auto workers strike expands across three assembly plants",
        "Options traders eye 5900 strike price ahead of expiry",
        "Major cyberattack disrupts trading at crypto exchange",
        "Hackers launch exploit attack on crypto bridge",
        "Senator attacks Fed chair policy over borrowing costs",
        "Opposition leader attacks government fiscal plan",
        "Mine strike halts silver production in Peru",
        "Miners' strikes halt Peru silver output",
    ],
)
def test_non_military_strikes_and_attacks_do_not_trigger_geopolitical_risk(title: str):
    cat = detect_category(title)
    events = {e.value for e in tm.detect_event_types(title, cat)}
    assert "GEOPOLITICAL_RISK" not in events, f"False GEOPOLITICAL_RISK for {title!r}: {events}"


def test_mine_strike_scores_as_commodity_supply_disruption():
    title = "Mine strike halts output at Peru's largest silver mine"
    cat = detect_category(title)
    events = {e.value for e in tm.detect_event_types(title, cat)}
    assert "COMMODITY_SUPPLY" in events
    assert "GEOPOLITICAL_RISK" not in events
    res = tm.resolve(title, cat)
    assert res[Asset.SILVER].direction is Direction.BULLISH
    assert res[Asset.GOLD].direction is Direction.BULLISH


def test_military_strikes_and_attacks_still_trigger_geopolitical_risk():
    for title in (
        "Bitcoin drops 2.2% as Ukraine, Iran strikes send oil toward one-month high",
        "Airstrikes and military attacks escalate conflict in the Middle East",
        "Drone strikes target oil infrastructure near Strait of Hormuz",
    ):
        cat = detect_category(title)
        events = {e.value for e in tm.detect_event_types(title, cat)}
        assert "GEOPOLITICAL_RISK" in events, f"Missing GEOPOLITICAL_RISK for {title!r}: {events}"


def test_cyberattack_on_exchange_scores_crypto_hack():
    title = "Major cyberattack disrupts crypto exchange operations"
    cat = detect_category(title)
    events = {e.value for e in tm.detect_event_types(title, cat)}
    assert "CRYPTO_HACK" in events
    assert "GEOPOLITICAL_RISK" not in events
    assert tm.resolve(title, cat)[Asset.BITCOIN].direction is Direction.BEARISH


# ---------------------------------------------------------------------------
# 5. LLM prompt & llm_analyze news-only rules
# ---------------------------------------------------------------------------
def test_system_prompt_excludes_price_derived_inputs():
    prompt = nc.SYSTEM_PROMPT.lower()
    # Must explicitly forbid scoring price moves, ratios, VIX, charts/technical, options
    assert "ratio" in prompt
    assert "vix" in prompt
    assert "options" in prompt or "0dte" in prompt
    assert "chart" in prompt or "technical" in prompt
    # Must return assets: [] for price-only headlines rather than "keep magnitude low"
    assert "keep magnitude low" not in prompt
    assert "assets\": []" in prompt or '"assets": []' in nc.SYSTEM_PROMPT


def test_llm_analyze_drops_pure_price_derived_hallucination_keeps_cause(monkeypatch):
    async def fake_chat(sys_prompt, user_prompt):
        return {
            "category": "Other",
            "importance": "LOW",
            "verification": "CONFIRMED",
            "event_title": "Price move",
            "event_summary": "Price moved.",
            "relevance_score": 0.5,
            "assets": [
                {
                    "asset": "XAUUSD",
                    "direction": "BEARISH",
                    "magnitude": 0.3,
                    "horizon": "intraday",
                    "priced_in": False,
                    "reason": "Gold fell 2.5%",
                    "transmission": "Price drop -> bearish",
                    "metal_character": "PRECIOUS",
                }
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_chat)

    pure_price = asyncio.run(
        nc.llm_analyze("Gold plunges 2.5% in thin Asian liquidity with no fresh catalyst")
    )
    assert pure_price.assets == []

    price_plus_cause = asyncio.run(
        nc.llm_analyze("Gold plunges 2% as Fed announces emergency rate hike")
    )
    assert len(price_plus_cause.assets) == 1


def test_llm_analyze_keeps_price_forecast_with_dollar_retreat_cause(monkeypatch):
    """REAL_11: 'Price Forecast' wrapper with real news cause ('US Dollar retreats') must NOT be clipped."""
    async def fake_chat(sys_prompt, user_prompt):
        return {
            "category": "USD/DXY",
            "importance": "MEDIUM",
            "verification": "CONFIRMED",
            "event_title": "US Dollar retreats",
            "event_summary": "US Dollar weakens, supporting precious metals.",
            "relevance_score": 0.75,
            "assets": [
                {
                    "asset": "XAGUSD",
                    "direction": "BULLISH",
                    "magnitude": 0.65,
                    "horizon": "intraday",
                    "priced_in": False,
                    "reason": "Weaker US dollar lowers headwind for silver",
                    "transmission": "Weak USD -> bullish silver",
                    "metal_character": "PRECIOUS",
                }
            ],
        }

    monkeypatch.setattr(nc, "_llm_call", fake_chat)

    res = asyncio.run(
        nc.llm_analyze(
            "Silver Price Forecast: XAG/USD bounces back strongly as US Dollar retreats - FXStreet"
        )
    )
    assert len(res.assets) == 1
    assert res.assets[0].asset.value == "XAGUSD"
    assert res.assets[0].direction.value == "BULLISH"


def test_macro_news_causes_not_broken_by_price_removal():
    """Removing bare price verbs must preserve non-price macro triggers."""
    from app.analysis.cue_rules import detect_direction

    assert detect_direction("Tensions ease as ceasefire holds fed").value == "BULLISH"
    assert detect_direction("Fed rules out rate hike as inflation concerns ease fed").value == "BULLISH"
    assert detect_direction("Unemployment rises to 4.3% vs 4.1% forecast fed", equity=True).value == "BEARISH"
    assert detect_direction("Unemployment falls to 3.8% vs 4.0% forecast fed", equity=True).value == "BULLISH"
    assert tq.directional_multiplier("Stocks rally on strong data") == 1.0
    assert tq.directional_multiplier(
        "Silver Price Forecast: XAG/USD bounces back strongly as US Dollar retreats - FXStreet"
    ) == 1.0
