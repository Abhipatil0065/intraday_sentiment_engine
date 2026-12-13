"""Accuracy scoring helpers for headline-level classification benchmarks.

Keeps three outcomes cleanly separated:
1. Irrelevant (expected_asset == "NONE"): correct ONLY when predicted_assets is empty.
2. Relevant directional (expected_direction in BULLISH/BEARISH/MIXED): correct when
   expected_asset is present in predicted_assets with matching direction.
3. Relevant but neutral (expected_direction == "NEUTRAL"): correct ONLY when
   expected_asset is explicitly present in predicted_assets with direction == "NEUTRAL".
   Dropping a relevant asset (predicted_assets missing expected_asset) NEVER counts
   as a correct NEUTRAL prediction.
"""
from __future__ import annotations

from collections.abc import Mapping


def is_asset_prediction_correct(
    expected_asset: str,
    expected_direction: str,
    predicted_assets: Mapping[str, str],
) -> bool:
    """Return True iff the prediction satisfies asset-tagging AND direction strictly."""
    want_asset = (expected_asset or "").strip().upper()
    want_dir = (expected_direction or "").strip().upper()
    pred = {str(k).strip().upper(): str(v).strip().upper() for k, v in predicted_assets.items()}

    if want_asset == "NONE":
        return len(pred) == 0

    if want_asset not in pred:
        # Never credit a dropped relevant asset as a correct NEUTRAL/directional hit.
        return False

    return pred[want_asset] == want_dir
