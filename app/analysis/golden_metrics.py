"""Accuracy scoring helpers for headline-level classification benchmarks.

Keeps outcomes cleanly separated:
1. Irrelevant (expected_asset == "NONE"): correct ONLY when predicted_assets is empty.
2. Pure price or flow headlines (with no news cause and NEUTRAL expectation):
   returning no asset (predicted_assets is empty) counts as CORRECT, as does
   tagging expected_asset with direction == "NEUTRAL".
3. Real news directional (expected_direction in BULLISH/BEARISH/MIXED): correct
   when expected_asset is present in predicted_assets with matching direction.
4. Real news neutral (expected_direction == "NEUTRAL"): correct ONLY when
   expected_asset is explicitly present in predicted_assets with direction == "NEUTRAL".
   Dropping a relevant asset from real news NEVER counts as a correct NEUTRAL.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

from app.analysis import text_quality as tq
from app.analysis.cue_rules import detect_category
from app.analysis.transmission_map import EventType, detect_event_types

_PURE_WHALE_FLOW_RE = re.compile(
    r"\bwhales?\b.*\b(?:moves?|moved|transfers?|transferred|deposits?|deposited|withdraws?|withdrew)\b",
    re.IGNORECASE,
)


def is_pure_price_or_flow(title: str) -> bool:
    """Return True when a headline is pure price/ratio/VIX/chart/options or pure on-chain flow."""
    cat = detect_category(title)
    has_ev = any(
        e is not EventType.GENERAL_MACRO
        for e in detect_event_types(title, cat)
    )
    if tq.is_pure_price_derived(title, has_news_event=has_ev):
        return True
    if not has_ev and _PURE_WHALE_FLOW_RE.search(title or ""):
        return True
    return False


def is_asset_prediction_correct(
    expected_asset: str,
    expected_direction: str,
    predicted_assets: Mapping[str, str],
    *,
    title: str = "",
    pure_price_or_flow: bool | None = None,
) -> bool:
    """Return True iff the prediction satisfies asset-tagging AND direction strictly."""
    want_asset = (expected_asset or "").strip().upper()
    want_dir = (expected_direction or "").strip().upper()
    pred = {str(k).strip().upper(): str(v).strip().upper() for k, v in predicted_assets.items()}

    if want_asset == "NONE":
        return len(pred) == 0

    if pure_price_or_flow is None and title:
        pure_price_or_flow = is_pure_price_or_flow(title)

    if pure_price_or_flow and want_dir == "NEUTRAL" and not pred:
        # Step 2/3 rule: pure price/flow items returning no asset count as correct.
        return True

    if want_asset not in pred:
        # Real news must keep its relevant asset; never credit a dropped asset as NEUTRAL.
        return False

    return pred[want_asset] == want_dir
