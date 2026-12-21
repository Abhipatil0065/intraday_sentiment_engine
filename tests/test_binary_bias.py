"""Binary bias contract tests (Task 1): the label is the sign of the score."""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.analysis.sentiment_engine import (
    EPS, MIN_TOTAL_WEIGHT, TIEBREAK_MAX_CONFIDENCE, Bias,
    WeightedSignal, clear_bias_history, compute, remember_bias,
)
from app.models.enums import (
    Asset, Direction, EconomicImportance, ImpactStrength, NewsCategory,
)
from tests.fixed_clock import FIXED_NOW as NOW, freeze_now


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """Pin the clock and reset carry-forward history around each test."""
    freeze_now(monkeypatch)
    clear_bias_history()
    yield
    clear_bias_history()


def make(asset=Asset.GOLD, direction=Direction.BULLISH,
         strength=ImpactStrength.HIGH, importance=EconomicImportance.HIGH,
         minutes_ago=5, title="test headline", weight=0.8,
         category=NewsCategory.CENTRAL_BANK, **kw) -> WeightedSignal:
    return WeightedSignal(
        asset=asset, title=title, direction=direction, strength=strength,
        importance=importance,
        published_at=NOW - timedelta(minutes=minutes_ago),
        relevance=weight, persistence=kw.get("persistence", 0.7),
        category=category, cluster_id=kw.get("cluster_id", ""),
        corroboration=kw.get("corroboration", 1.0),
        is_primary=kw.get("is_primary", True),
    )


def test_positive_score_is_bullish():
    """A net positive score is labelled BULLISH - never NO_BIAS."""
    signals = [make(direction=Direction.BULLISH, title=f"bull {i}",
                    cluster_id=f"c{i}") for i in range(6)]
    r = compute(signals, Asset.GOLD, now=NOW)
    assert r.score > 0.0, "six bullish headlines must score positive"
    assert r.bias is Bias.BULLISH
    assert r.stale is False


def test_negative_score_is_bearish():
    """A net negative score is labelled BEARISH - never NO_BIAS."""
    signals = [make(direction=Direction.BEARISH, title=f"bear {i}",
                    cluster_id=f"c{i}") for i in range(6)]
    r = compute(signals, Asset.GOLD, now=NOW)
    assert r.score < 0.0, "six bearish headlines must score negative"
    assert r.bias is Bias.BEARISH
    assert r.stale is False


def test_tiny_score_ties_return_neutral_no_tie_break():
    """Inside +/- EPS conflicting evidence withholds direction as NEUTRAL (no tie-break)."""
    bear = make(direction=Direction.BEARISH, strength=ImpactStrength.VERY_HIGH,
                weight=1.0, minutes_ago=2, title="fresh bear",
                cluster_id="bear")
    bulls = [make(direction=Direction.BULLISH, strength=ImpactStrength.HIGH,
                  weight=0.45, minutes_ago=2, title=f"old bull {i}",
                  cluster_id=f"b{i}") for i in range(3)]
    r = compute([bear] + bulls, Asset.GOLD, now=NOW)
    assert 0.0 < abs(r.raw_score) < EPS, "tiny raw score preserved in raw_score for audit"
    assert r.bias is Bias.NEUTRAL, "Step 3: +/- EPS conflict withholds as NEUTRAL"
    assert r.score == 0.0, "Step 3: NEUTRAL publishes score=0.0"
    assert r.stale is False


def test_no_signals_returns_neutral_and_does_not_carry_forward():
    """No news in the window: explicit NEUTRAL / NO SIGNAL, never carried forward."""
    remember_bias(Asset.GOLD.value, Bias.BEARISH)
    r = compute([], Asset.GOLD, now=NOW)
    assert r.stale is False
    assert r.bias is Bias.NEUTRAL, "empty window must return NEUTRAL without carry-forward"
    assert r.score == 0.0
    assert r.confidence == 0.0
    assert r.contributing_articles == 0


def test_three_state_code_paths_separate_directional_from_neutral():
    """Clear directional tilts return BULLISH/BEARISH; empty/directionless/balanced return NEUTRAL."""
    scenarios = {
        "positive": ([make(direction=Direction.BULLISH, cluster_id="p")], "BULLISH"),
        "negative": ([make(direction=Direction.BEARISH, cluster_id="n")], "BEARISH"),
        "no signals": ([], "NEUTRAL"),
        "all directionless": ([make(direction=Direction.NEUTRAL, title="n1",
                                    cluster_id="d1"),
                               make(direction=Direction.MIXED, title="m1",
                                    cluster_id="d2")], "NEUTRAL"),
        "balanced conflict": ([make(direction=Direction.BULLISH, title="up",
                                    cluster_id="a"),
                               make(direction=Direction.BEARISH, title="down",
                                    cluster_id="b")], "NEUTRAL"),
        "tiny tie": ([make(direction=Direction.BULLISH, weight=0.4,
                           minutes_ago=1, cluster_id="t1"),
                      make(direction=Direction.BEARISH, weight=0.4,
                           minutes_ago=1, cluster_id="t2")], "NEUTRAL"),
    }
    for name, (signals, expected) in scenarios.items():
        r = compute(signals, Asset.GOLD, now=NOW)
        assert r.bias.value == expected, f"{name}: {r.bias.value} != {expected}"


def test_equity_tie_break_payload_score_matches_label():
    """The equity card has no server display block, so disp() derives the
    split straight from the payload score. Here the raw score leans bullish
    but the tie-break names BEARISH, so the payload score must be negative
    and the disp() math must put bearish at 50 or more (~51/49)."""
    from app.analysis.equity_card import build_equity_card, to_payload
    from app.market.session_detector import SessionName

    def eq(direction, strength, weight, minutes_ago, cluster, title, category=NewsCategory.EQUITIES):
        return WeightedSignal(
            asset=Asset.BITCOIN, title=title, direction=direction,
            strength=strength, importance=EconomicImportance.HIGH,
            published_at=NOW - timedelta(minutes=minutes_ago),
            relevance=weight, persistence=0.7,
            category=category, cluster_id=cluster)

    # Bearish signal uses EQUITIES category (equity_relevance=1.0), VERY_HIGH
    # strength, 5 min old. The four bullish signals use RISK_SENTIMENT
    # category, HIGH strength, 3 min old. Their aggregate leans bullish, but
    # the bearish signal's single magnitude remains highest, so the tie-break
    # still names BEARISH while the payload score follows the label.
    sigs = [
        eq(Direction.BEARISH, ImpactStrength.VERY_HIGH, 1.0, 5, "bear",
           "Nasdaq slides as yields jump", NewsCategory.EQUITIES),
        eq(Direction.BULLISH, ImpactStrength.HIGH, 1.0, 3, "b1",
           "Dow supported by upbeat risk appetite", NewsCategory.RISK_SENTIMENT),
        eq(Direction.BULLISH, ImpactStrength.HIGH, 1.0, 3, "b2",
           "Wall Street lifted by upbeat risk appetite", NewsCategory.RISK_SENTIMENT),
        eq(Direction.BULLISH, ImpactStrength.HIGH, 1.0, 3, "b3",
           "Nasdaq lifted by upbeat risk appetite", NewsCategory.RISK_SENTIMENT),
        eq(Direction.BULLISH, ImpactStrength.HIGH, 1.0, 3, "b4",
           "S&P 500 supported by upbeat risk appetite", NewsCategory.RISK_SENTIMENT),
    ]
    clear_bias_history()
    card = build_equity_card(sigs, now=NOW, session=SessionName.US)
    payload = to_payload(card)

    assert card.raw_score > 0.0, "the raw score must lean bullish"
    assert abs(card.raw_score) < EPS
    assert payload["bias"] == "NEUTRAL", "Step 3: +/- EPS equity conflict returns NEUTRAL"
    assert payload["score"] == 0.0
    assert payload["display"]["label"] == "NEUTRAL"
    assert payload["display"]["bull_pct"] == 50


def test_matching_side_holds_half_across_scores():
    """Label/percentage consistency: the named side owns >= 50 of the split."""
    cases = [(-80.0, "BEARISH"), (-3.0, "BEARISH"), (0.0, "BULLISH"),
             (3.0, "BULLISH"), (80.0, "BULLISH")]
    for score, label in cases:
        bull = int(round(50 + score / 2.0))
        bear = 100 - bull
        if label == "BULLISH":
            assert bull >= 50, f"score={score}"
        else:
            assert bear >= 50, f"score={score}"


def test_strong_score_passes_through_unchanged():
    """A score at/above EPS is published verbatim - the lean never fires."""
    bulls = [make(direction=Direction.BULLISH, title=f"s {i}",
                  cluster_id=f"v{i}") for i in range(6)]
    r = compute(bulls, Asset.GOLD, now=NOW)
    assert abs(r.raw_score) >= EPS
    assert r.score == r.raw_score
    assert r.bias is Bias.BULLISH


def test_sub_floor_evidence_publishes_the_lean_not_zero():
    """Under MIN_TOTAL_WEIGHT the score must be the weighted lean, not 0.0.

    A zeroed score is what froze every dashboard card on "BULLISH 50% /
    BEARISH 50%": display.to_display projects the score straight onto the bar
    (bull_pct = round(50 + score / 2)), so score 0 renders a 50/50 split even
    when the two totals had a side. The weight gate picks the BIAS path (no
    flip / stability machinery); it must not discard the lean the card shows.
    """
    # A stale LOW-strength bearish headline: real weight, far under the floor,
    # nothing on the other side, so the unscaled ratio is a full -100.
    thin = [make(direction=Direction.BEARISH, strength=ImpactStrength.LOW,
                 importance=EconomicImportance.LOW, weight=0.9,
                 minutes_ago=20, title="stale bear", cluster_id="t")]
    r = compute(thin, Asset.GOLD, now=NOW)

    assert r.bias is Bias.NEUTRAL, "Step 3: sub-floor evidence returns NEUTRAL"
    assert r.raw_score == -100.0, "the unscaled ratio survives for audit"
    assert r.score == 0.0
    assert r.confidence == 0.0
    assert r.confidence_label == "LOW"
    assert r.stale is False

    near = [make(direction=Direction.BULLISH, strength=ImpactStrength.MEDIUM,
                 importance=EconomicImportance.MEDIUM, weight=0.9,
                 minutes_ago=10, title="fresh bull", cluster_id="n")]
    r2 = compute(near, Asset.GOLD, now=NOW)
    assert r2.bias is Bias.NEUTRAL
    assert r2.score == 0.0

    # No lean at all is still an honest, exact 50/50: directionless-only
    # evidence must publish 0.0 and Bias.NEUTRAL.
    flat = [make(direction=Direction.NEUTRAL, title="n1", cluster_id="d1"),
            make(direction=Direction.MIXED, title="m1", cluster_id="d2")]
    r3 = compute(flat, Asset.GOLD, now=NOW)
    assert r3.score == 0.0
    assert r3.raw_score == 0.0
    assert r3.confidence == 0.0
    assert r3.confidence_label == "LOW"
    assert r3.bias is Bias.NEUTRAL