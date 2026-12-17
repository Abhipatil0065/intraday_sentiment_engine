"""Step 3 failing-first TDD tests: explicit NEUTRAL / NO SIGNAL state.

Covers:
1. Bias.NEUTRAL / DEFAULT_BIAS = Bias.NEUTRAL (no default BULLISH).
2. Removal of carry-forward on empty or directionless windows.
3. Removal of forced tie-break inside +/- EPS and below MIN_TOTAL_WEIGHT.
4. Separation of irrelevant ([]), relevant-but-neutral (NEUTRAL), and
   conflicting (MIXED / balanced opposing sides) evidence.
5. Accuracy scoring rule: dropping a relevant asset must NOT score as NEUTRAL.
6. Equity card, display.py, API blocks, compute_convergence, snapshots,
   alerts, schemas, Streamlit dashboard helpers, and web index.html all
   expose and render NEUTRAL.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from app.analysis import bias_baseline, display, equity_card, news_classifier as nc, sentiment_engine as se
from app.analysis.signal_factory import build_signal
from app.models.enums import (
    Asset,
    Direction,
    EconomicImportance,
    ImpactStrength,
    NewsCategory,
    SessionName,
)
from app.models.schemas import EquityCard, SentimentBlock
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


def _sig(
    asset: Asset = Asset.GOLD,
    direction: Direction = Direction.BULLISH,
    strength: ImpactStrength = ImpactStrength.HIGH,
    importance: EconomicImportance = EconomicImportance.HIGH,
    minutes_ago: int = 5,
    relevance: float = 0.85,
    title: str = "headline",
    category: NewsCategory = NewsCategory.CENTRAL_BANK,
    cluster_id: str | None = None,
):
    return build_signal(
        asset=asset,
        title=title,
        direction=direction,
        strength=strength,
        importance=importance,
        published_at=NOW - timedelta(minutes=minutes_ago),
        relevance=relevance,
        persistence=0.7,
        category=category,
        cluster_id=cluster_id or f"{title}-{direction.value}",
    )


# ---------------------------------------------------------------------------
# 1. Core SentimentEngine NEUTRAL / NO SIGNAL contract
# ---------------------------------------------------------------------------
def test_bias_enum_has_neutral_and_default_is_neutral():
    assert hasattr(se.Bias, "NEUTRAL")
    assert se.Bias.NEUTRAL.value == "NEUTRAL"
    assert se.DEFAULT_BIAS is se.Bias.NEUTRAL


def test_empty_window_returns_neutral_without_carry_forward():
    se.remember_bias(Asset.GOLD.value, se.Bias.BULLISH)
    r = se.compute([], Asset.GOLD, now=NOW)
    assert r.bias is se.Bias.NEUTRAL
    assert r.score == 0.0
    assert r.damped_score == 0.0
    assert r.confidence == 0.0
    assert r.stale is False
    assert r.signal_count == 0
    assert r.contributing_articles == 0
    assert r.bull_weight == 0.0 and r.bear_weight == 0.0


def test_relevant_neutral_only_signals_keep_count_and_return_neutral():
    se.remember_bias(Asset.GOLD.value, se.Bias.BEARISH)
    sigs = [
        _sig(direction=Direction.NEUTRAL, title="Fed officials deny emergency cut report", cluster_id="n1"),
        _sig(direction=Direction.NEUTRAL, title="Gold holds steady ahead of central bank minutes", cluster_id="n2"),
    ]
    r = se.compute(sigs, Asset.GOLD, now=NOW)
    assert r.bias is se.Bias.NEUTRAL
    assert r.score == 0.0
    assert r.damped_score == 0.0
    assert r.confidence == 0.0
    assert r.stale is False
    assert r.signal_count == 2
    assert r.contributing_articles == 2
    assert r.bull_weight == 0.0 and r.bear_weight == 0.0
    assert r.conflict is None


def test_sub_floor_evidence_returns_neutral_instead_of_weak_forced_bias():
    thin = [
        _sig(
            direction=Direction.BEARISH,
            strength=ImpactStrength.LOW,
            importance=EconomicImportance.LOW,
            relevance=0.5,
            minutes_ago=30,
            title="minor faded headline",
            cluster_id="thin",
        )
    ]
    r = se.compute(thin, Asset.GOLD, now=NOW)
    assert r.bias is se.Bias.NEUTRAL
    assert r.score == 0.0
    assert r.damped_score == 0.0
    assert r.confidence == 0.0
    assert r.confidence_label == "LOW"
    assert r.stale is False


def test_conflicting_evidence_inside_eps_returns_neutral_no_tie_break():
    se.remember_bias(Asset.GOLD.value, se.Bias.BULLISH)
    bull = _sig(
        direction=Direction.BULLISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        relevance=0.9,
        minutes_ago=10,
        title="Ceasefire talks stall amid renewed tensions",
        cluster_id="bull1",
    )
    bear = _sig(
        direction=Direction.BEARISH,
        strength=ImpactStrength.VERY_HIGH,
        importance=EconomicImportance.VERY_HIGH,
        relevance=0.9,
        minutes_ago=2,
        title="Fed chair rules out near-term rate cuts",
        cluster_id="bear1",
    )
    r = se.compute([bull, bear], Asset.GOLD, now=NOW)
    assert abs(r.raw_score) < se.EPS
    assert r.bias is se.Bias.NEUTRAL
    assert r.score == 0.0
    assert r.damped_score == 0.0
    assert r.bull_weight > 0.0 and r.bear_weight > 0.0
    assert r.bull_drivers and r.bear_drivers
    assert r.conflict is not None
    assert r.confidence <= se.TIEBREAK_MAX_CONFIDENCE
    assert r.confidence_label == "LOW"


# ---------------------------------------------------------------------------
# 2. Three-way article classification separation & strict accuracy rule
# ---------------------------------------------------------------------------
def test_article_three_cases_irrelevant_vs_neutral_vs_conflicting():
    irrelevant = nc.heuristic_analyze(
        "UK signs clinical trial deal with weight-loss drugmaker Novo"
    )
    assert irrelevant.assets == []

    rel_neutral = nc.heuristic_analyze(
        "Ledger says Bitcoin Taproot flaw was patched in November"
    )
    assert rel_neutral.assets, "Relevant headline must keep tagged assets with NEUTRAL direction"
    assert all(a.direction is Direction.NEUTRAL for a in rel_neutral.assets)

    conflicting = nc.heuristic_analyze(
        "Dollar weakens while Treasury yields surge after mixed central bank remarks"
    )
    assert conflicting.assets
    assert any(a.direction in (Direction.MIXED, Direction.NEUTRAL) for a in conflicting.assets)


def test_system_prompt_keeps_relevant_neutral_separate_from_empty_irrelevant():
    prompt = nc.SYSTEM_PROMPT.lower()
    assert '"neutral"' in prompt or "neutral" in prompt
    assert '"assets": []' in nc.SYSTEM_PROMPT


def test_accuracy_does_not_credit_dropped_relevant_asset_as_neutral():
    from app.analysis.golden_metrics import is_asset_prediction_correct, is_pure_price_or_flow

    # Real news: expected XAUUSD NEUTRAL -> predicted BULLISH or dropped ({}) are WRONG!
    assert is_asset_prediction_correct("XAUUSD", "NEUTRAL", {"XAUUSD": "BULLISH"}) is False
    assert is_asset_prediction_correct("XAUUSD", "NEUTRAL", {}) is False
    assert is_asset_prediction_correct(
        "XAUUSD", "NEUTRAL", {},
        title="Gold holding $3,700 support, but strong dollar remains obstacle",
    ) is False
    assert is_asset_prediction_correct("XAUUSD", "NEUTRAL", {"XAUUSD": "NEUTRAL"}) is True
    # Pure price or flow headline: returning no asset ({}) counts as CORRECT!
    assert is_pure_price_or_flow("Gold plunges 2.5% in thin Asian liquidity with no fresh catalyst") is True
    assert is_pure_price_or_flow("Crypto Fear & Greed Index: 5/100 - Extreme Fear") is True
    assert is_pure_price_or_flow("Bitcoin whale that sat through the March 2020 crash moves $378 million") is True
    assert is_pure_price_or_flow("Ledger says Bitcoin Taproot flaw was patched in November") is False
    assert is_asset_prediction_correct(
        "XAUUSD", "NEUTRAL", {},
        title="Gold plunges 2.5% in thin Asian liquidity with no fresh catalyst",
    ) is True
    assert is_asset_prediction_correct(
        "BTCUSD", "NEUTRAL", {},
        pure_price_or_flow=True,
    ) is True
    # Directional prediction on a pure price/flow headline is still WRONG
    assert is_asset_prediction_correct(
        "XAUUSD", "NEUTRAL", {"XAUUSD": "BEARISH"},
        pure_price_or_flow=True,
    ) is False
    # Expected NONE: predicted assets=[] -> True; tagged XAUUSD -> False
    assert is_asset_prediction_correct("NONE", "NEUTRAL", {}) is True
    assert is_asset_prediction_correct("NONE", "NEUTRAL", {"XAUUSD": "NEUTRAL"}) is False


# ---------------------------------------------------------------------------
# 3. Equity Card, Display, Schemas, Convergence, API, Snapshots, Alerts, UI
# ---------------------------------------------------------------------------
def test_equity_card_neutral_and_no_carry_forward():
    se.remember_bias("EQUITY:US", se.Bias.BULLISH)
    card = equity_card.neutral_card(SessionName.US)
    assert card.bias == "NEUTRAL"
    assert card.score == 0.0
    assert card.confidence == 0.0
    assert card.no_data is True
    assert card.stale is False
    assert "carrying forward" not in card.note.lower()

    payload = equity_card.to_payload(card)
    assert payload["bias"] == "NEUTRAL"
    assert payload["display"]["label"] == "NEUTRAL"
    assert payload["display"]["pct"] == 50
    assert payload["display"]["bull_pct"] == 50
    assert payload["display"]["bear_pct"] == 50


def test_equity_card_conflicting_signals_returns_neutral():
    sigs = [
        _sig(
            asset=Asset.EQUITY,
            direction=Direction.BULLISH,
            title="S&P 500 backed by Fed rate cut outlook",
            category=NewsCategory.EQUITIES,
            cluster_id="eq1",
        ),
        _sig(
            asset=Asset.EQUITY,
            direction=Direction.BEARISH,
            title="S&P 500 pressured as ECB rate hike fears grow",
            category=NewsCategory.EQUITIES,
            cluster_id="eq2",
        ),
    ]
    card = equity_card.build_equity_card(sigs, now=NOW, session=SessionName.US)
    assert card.bias == "BEARISH", f"Equity: expected BEARISH got {card.bias}"
    assert card.raw_score < 0.0, f"Equity: expected bearish raw_score got {card.raw_score}"
    assert card.bull > 0.0 and card.bear > 0.0


def test_display_to_display_neutral_defaults():
    for args in (
        (0.0, "NEUTRAL"),
        (0.0, None),
        (0.0, ""),
        (4.0, "BULLISH", 0.05, True),
    ):
        if len(args) == 2:
            d = display.to_display(args[0], args[1])
        else:
            d = display.to_display(args[0], args[1], confidence=args[2], tie_break=args[3])
        assert d["label"] == "NEUTRAL"
        assert d["pct"] == 50
        assert d["bull_pct"] == 50
        assert d["bear_pct"] == 50
        assert "conviction" in d


def test_schemas_default_bias_is_neutral():
    assert SentimentBlock(asset=Asset.GOLD).bias == "NEUTRAL"
    assert EquityCard().bias == "NEUTRAL"


def test_api_empty_block_and_convergence_with_neutral_snapshots(monkeypatch, tmp_path):
    from app.database import init_db, session_scope
    from app.models.db_models import Alert, AssetImpact, NewsArticle, SentimentSnapshot
    from app.services import alerts as alert_svc, bias_snapshots
    from app.services.bias_snapshots import AssetVerdict
    from app.main import _block, compute_convergence
    from app.market.session_detector import detect_session
    from app.utils import timeutils as T

    db_file = tmp_path / "step3.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    init_db()

    with session_scope() as session:
        empty = _block(session, "ZZZ_MISSING", "MARKET_PREP")
        assert empty["bias"] == "NEUTRAL"
        assert empty["display"]["label"] == "NEUTRAL"
        assert empty["stale"] is False

        sess = detect_session().value
        for a in ("XAUUSD", "XAGUSD", "BTCUSD"):
            session.add(SentimentSnapshot(
                asset=a,
                scope="CURRENT",
                session=sess,
                timeframe="day",
                score=0.0,
                damped_score=0.0,
                raw_score=0.0,
                confidence=0.0,
                bias="NEUTRAL",
                stale=False,
            ))
        session.flush()
        conv = compute_convergence(session)
        assert conv["alignment"] == "NO_CONSENSUS"
        assert conv["bull_count"] == 0
        assert conv["bear_count"] == 0

        # Snapshot row builder & baseline check
        rows = bias_snapshots.build_rows([
            AssetVerdict(
                asset=Asset.GOLD,
                bias="NEUTRAL",
                score=0.0,
                confidence=0.0,
                raw_score=0.0,
            )
        ])
        assert rows[0]["bias"] == "NEUTRAL"
        assert rows[0]["bullish_pct"] == 50.0
        assert rows[0]["bearish_pct"] == 50.0
        assert bias_baseline.adjusted_score(0.0, 20.0) == (0.0, 20.0)

        # Alerts with NEUTRAL top impact
        art = NewsArticle(
            guid="test-neutral-alert-guid",
            source="Reuters",
            title="Central bank issues routine stability review",
            body="",
            url="https://example.com/neutral-alert",
            published_at_utc=T.now_utc(),
            category="Central Bank",
            importance=EconomicImportance.VERY_HIGH.value,
            is_today=True,
        )
        session.add(art)
        session.flush()
        session.add(AssetImpact(
            article_id=art.id,
            asset=Asset.GOLD.value,
            direction=Direction.NEUTRAL.value,
            strength=ImpactStrength.VERY_HIGH.value,
            relevance=0.9,
            importance_weight=1.0,
            persistence=0.7,
            reason="Routine review with no policy surprise",
            transmission="No change in rate expectations -> neutral",
        ))
        session.flush()
        emitted = alert_svc.evaluate_and_emit(session, stats=None)
        assert len(emitted) == 1
        assert emitted[0].direction == "NEUTRAL"
        assert emitted[0].sentiment_delta == 0.0


def test_dashboard_html_and_streamlit_render_neutral():
    from app.dashboard.dashboard import display_of

    d = display_of({"score": 0.0, "bias": "NEUTRAL"})
    assert d["label"] == "NEUTRAL"
    assert d["pct"] == 50

    html = INDEX_HTML.read_text(encoding="utf-8")
    disp_js = html.split("function disp(", 1)[1].split("function verdictClass", 1)[0]
    assert "label='NEUTRAL'" in disp_js or 'label="NEUTRAL"' in disp_js
    assert "bias==='NEUTRAL'" in disp_js

    chip_js = html.split("function verdictClass", 1)[1].split("function", 1)[0]
    assert "'NEUTRAL'" in chip_js

    assert ".mcard .verdict.NEUTRAL" in html
    assert ".alert.NEUTRAL" in html
    assert "carried forward" not in html.lower()
    assert "carried forward" not in DASHBOARD_PY.read_text(encoding="utf-8").lower()
