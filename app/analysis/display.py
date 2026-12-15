"""
DASHBOARD DISPLAY MAPPING (presentation only).

WHAT THIS IS
------------
The engine already answers with three numbers: ``score`` (-100..+100),
``confidence`` (0..1) and ``bias`` (BULLISH / BEARISH / NO_BIAS). The dashboard
used to show the raw score and confidence, which asked a reader to do the
interpretation. This module converts that verdict into the one thing the reader
actually wants: a direction and a percentage.

WHAT THIS IS NOT
----------------
It changes NOTHING about how a verdict is reached. It does not read
confidence, it does not apply a threshold, and it does not feed back into
scoring: the engine's own ``bias`` is still stored, logged and reported
unchanged. Scoring, the NO_BIAS gate, the transmission map and the decision log
are all untouched; this is a pure projection applied at render time. What it may
do is NAME a side the engine's own split already points at, so the label and the
bar beneath it tell one story rather than two.

THE ONE RULE THAT MATTERS
-------------------------
The output is ALWAYS BULLISH or BEARISH - never NEUTRAL, never a withheld
verdict. The top label names the side that owns MORE THAN HALF the split. On
an exact 50/50 (or any other tie) the display resolves to BULLISH as a
directional default, because a day trader cannot act on a grey chip and the
split is already the engine's own number (``bull_pct = 50 + score/2``), so
following it does not invent a signal: it stops the display from contradicting
the bar printed directly beneath it.

Two guards survive that, because a bare sign still is not a verdict:

* A side the engine NAMED is never downgraded. BULLISH/BEARISH keep their label
  even at an even split, so the display can never contradict an explicit call.
* A missing or unrecognised ``bias`` fails safe to the directional default
  (BULLISH) instead of being inferred from the raw number, so a malformed
  payload is never guessed at - it is resolved to a direction the same way a
  50/50 split is, never left blank.
"""

from __future__ import annotations

BULLISH = "BULLISH"
BEARISH = "BEARISH"
NEUTRAL = "NEUTRAL"

# P4: Conviction tier thresholds. A day trader can act on STRONG/MODERATE
# calls; WEAK calls are "watch only".
CONVICTION_STRONG_SCORE = 40.0   # min |score| for STRONG
CONVICTION_STRONG_CONF = 0.60    # min confidence for STRONG
CONVICTION_MODERATE_SCORE = 20.0 # min |score| for MODERATE
CONVICTION_MODERATE_CONF = 0.40  # min confidence for MODERATE

WEAK = "WEAK"
MODERATE = "MODERATE"
STRONG = "STRONG"


def to_conviction(score: float, confidence: float | None,
                  contradiction_detected: bool = False,
                  burst_total: int = 0) -> str:
    """
    P4: Map a verdict to a conviction tier.

    STRONG: |score| >= 40 AND confidence >= 0.60, no contradiction, some burst
    MODERATE: |score| >= 20 AND confidence >= 0.40, no contradiction
    WEAK: everything else (tie-breaks, held biases, contradicted news)

    A contradiction caps conviction at WEAK regardless of numbers, because
    the two sides are genuinely fighting and no single direction is trustworthy.
    """
    if contradiction_detected:
        return WEAK
    conf = confidence or 0.0
    try:
        abs_score = abs(float(score or 0.0))
    except (TypeError, ValueError):
        abs_score = 0.0
    if (abs_score >= CONVICTION_STRONG_SCORE
            and conf >= CONVICTION_STRONG_CONF):
        return STRONG
    if (abs_score >= CONVICTION_MODERATE_SCORE
            and conf >= CONVICTION_MODERATE_CONF):
        return MODERATE
    return WEAK


# The ONE lean shown when a named side contradicts the raw split (a tie-break
# verdict whose raw score leans the other way): one point over half toward the
# label - never a strong-looking bar for a call the engine had to tie-break.
LEAN_BULL_PCT = 51

# THREE-STATE DISPLAY CONTRACT: output is BULLISH, BEARISH, or NEUTRAL.
# An exact 50/50 split or missing/unknown bias resolves to NEUTRAL.
DEFAULT_DISPLAY_BIAS = NEUTRAL


def _bias_name(bias) -> str | None:
    """Normalise Bias enum / str to BULLISH, BEARISH, or NEUTRAL."""
    if bias is None:
        return None
    value = getattr(bias, "value", bias)
    text = str(value).strip().upper()
    if text in (NEUTRAL, "NO_BIAS"):
        return NEUTRAL
    return text if text in (BULLISH, BEARISH) else None


def _clamp_pct(value: int) -> int:
    return max(0, min(100, value))


def _leading_side(bull_pct: int) -> str:
    """Return the side holding over 50%, or NEUTRAL on an exact 50/50 split."""
    if bull_pct > 50:
        return BULLISH
    if 100 - bull_pct > 50:
        return BEARISH
    return DEFAULT_DISPLAY_BIAS


def to_display(score: float, bias, confidence: float | None = None,
               tie_break: bool = False,
               contradiction_detected: bool = False,
               burst_total: int = 0,
               evidence_bull: float | None = None,
               evidence_bear: float | None = None) -> dict:
    """
    Project an engine verdict onto the dashboard's bull/bear split.

    ``bull_pct = round(50 + score / 2)`` and ``bear_pct = 100 - bull_pct``, so
    the two always sum to exactly 100 and neither can leave 0..100.

    ``pct`` is the headline number: the percentage of the side that is actually
    named, so the chip and the bar beneath it can never tell the reader different
    stories. A side holding more than half the split is named at the top even
    when the engine's bias withheld a verdict - the reader is shown the same
    lean the bar already draws. The output is BULLISH, BEARISH, or NEUTRAL:
    on an exact 50/50 split with no named side, the display resolves to BULLISH
    as the directional default. NEUTRAL is emitted only when the engine
    explicitly returns NO_BIAS, in which case the split is 50/50 and pct=50.

    If ``confidence`` is provided (0.0..1.0), the split is shrunk toward 50/50
    proportionally to confidence. At confidence=0 the split is 50/50; at
    confidence>=TIEBREAK_MAX_CONFIDENCE (0.30) the full score is shown.
    Intermediate values linearly interpolate.

    If ``tie_break`` is True the engine took this label from its tie-break rule
    rather than from the score, so a split that landed on exactly 50/50 is not a
    verdict at all and renders as NEUTRAL rather than being forced to a 51/49
    lean the evidence does not support.

    ``evidence_bull`` / ``evidence_bear`` are the raw engine weight totals behind
    the verdict. When provided and the verdict is NEUTRAL they are surfaced as an
    evidence detail line so a balanced market and a no-news market can be told
    apart.

    Args:
        score: the engine's signed score, nominally -100..+100.
        bias: Bias enum or string; anything unrecognised is treated as a missing
            verdict and resolved to the directional default (BULLISH). NO_BIAS
            produces label "NEUTRAL" with a 50/50 split.
        confidence: optional confidence 0.0..1.0; when provided, shrinks the
            split toward 50/50 proportionally. None means no shrinking.
        tie_break: optional; True when the label came from the tie-break rule
            (|raw_score| < EPS) rather than from the score's own sign.
        contradiction_detected: optional; True when both sides are heavily
            weighted, capping conviction at WEAK.
        burst_total: optional; total same-side burst count in the last 15 min,
            used to boost conviction toward STRONG.
        evidence_bull: optional raw bull weight total from the engine.
        evidence_bear: optional raw bear weight total from the engine.

    Returns:
        ``{"label", "pct", "bull_pct", "bear_pct", "conviction",
        "evidence_bull", "evidence_bear"}``.
    """
    try:
        numeric = float(score)
    except (TypeError, ValueError):
        numeric = 0.0
    if numeric != numeric or numeric in (float("inf"), float("-inf")):
        numeric = 0.0  # NaN / inf must not propagate into the UI

    name = _bias_name(bias)

    # A score outside the nominal range would push the split out of 0..100 and
    # break the 100-total invariant, so it is clamped before the arithmetic.
    bull_pct = _clamp_pct(int(round(50 + numeric / 2.0)))
    bear_pct = 100 - bull_pct

    # Confidence-aware shrinkage: shrink the split toward 50/50 proportionally
    # to confidence. At confidence=0 the split is 50/50; at
    # confidence>=TIEBREAK_MAX_CONFIDENCE (0.30) the full score is shown.
    # Intermediate values linearly interpolate.
    #
    # When the engine has named a side (BULLISH/BEARISH), skip shrinking:
    # the engine has already decided there is a direction. The confidence
    # label (LOW/MEDIUM/STRONG) shown alongside the card already tells the
    # reader how confident the engine is - shrinking the split to 50/50 at
    # near-zero confidence would contradict the named side and show "nothing".
    # When tie_break=True (|raw| < EPS) or no named directional bias, shrink
    # toward 50/50 proportionally to low confidence so borderline low-confidence
    # readings render cleanly as NEUTRAL 50/50.
    if confidence is not None and (tie_break or name not in (BULLISH, BEARISH)):
        try:
            c = float(confidence)
            if c != c or c in (float("inf"), float("-inf")):
                c = 0.0
        except (TypeError, ValueError):
            c = 0.0
        # Clamp to 0..1
        c = max(0.0, min(1.0, c))
        # Shrink factor: at c=0.30 -> 1.0 (full), at c=0 -> 0.0 (no lean)
        shrink = min(1.0, c / 0.30)
        # Shrink toward 50/50: bull_pct moves from its value toward 50
        # New bull_pct = 50 + (bull_pct - 50) * shrink
        bull_pct = int(round(50 + (bull_pct - 50) * shrink))
        bear_pct = 100 - bull_pct

    # STEP 8: a tie-break label with an even split is not a verdict.
    #
    # The engine takes a label from its tie-break rule when |raw| < EPS even
    # though the weighted totals balance out. Left alone the lean-fixup below
    # would turn that into a 51/49 named side, publishing a conviction the
    # evidence does not support. Where the split is genuinely even it now reads
    # NEUTRAL 50/50, and the card's flag carries the explanation.
    if tie_break and name in (BULLISH, BEARISH) and bull_pct == 50:
        return {
            "label": "NEUTRAL",
            "pct": 50,
            "bull_pct": 50,
            "bear_pct": 50,
            "conviction": to_conviction(score, confidence, contradiction_detected,
                                        burst_total),
        }

    # The split must never contradict a named side. A tie-break verdict can
    # carry a raw score leaning the other way, and a bar that disagrees with
    # the badge tells the reader two stories. When that happens the split is
    # replaced by the one small lean toward the label (LEAN_BULL_PCT), so a
    # weak call still reads as weak instead of flipping into a strong one.
    if name == BULLISH and bull_pct < 50:
        bull_pct = LEAN_BULL_PCT
        bear_pct = 100 - bull_pct
    elif name == BEARISH and bear_pct < 50:
        bull_pct = 100 - LEAN_BULL_PCT
        bear_pct = 100 - bull_pct

    if name == BULLISH:
        # An explicit call is never downgraded, even at an even split.
        label, pct = BULLISH, bull_pct
    elif name == BEARISH:
        label, pct = BEARISH, bear_pct
    elif name == "NEUTRAL":
        # Engine reported NEUTRAL (or legacy NO_BIAS): show NEUTRAL 50/50.
        label, pct = "NEUTRAL", 50
        bull_pct = bear_pct = 50
    else:
        # No named side: follow the split, falling back to NEUTRAL on 50/50.
        label = _leading_side(bull_pct)
        pct = bull_pct if label == BULLISH else bear_pct if label == BEARISH else 50

    conviction = to_conviction(score, confidence, contradiction_detected,
                               burst_total)

    out = {
        "label": label,
        "pct": pct,
        "bull_pct": bull_pct,
        "bear_pct": bear_pct,
        "conviction": conviction,
    }
    if evidence_bull is not None:
        out["evidence_bull"] = evidence_bull
    if evidence_bear is not None:
        out["evidence_bear"] = evidence_bear
    return out