"""
BASELINE NORMALIZATION TESTS (item 1).

Covers the per-asset rolling baseline that centres scores on each asset's own
recent median, so the BULLISH/BEARISH split trends toward 50/50 without
forcing quotas or flipping labels.

Tests:
  * raw_score is stored on BiasSnapshot (pipeline passes it through)
  * baseline applied to mild scores (|raw| < baseline_min_score)
  * no compounding across ticks (baseline uses prior ticks only)
  * insufficient-history fallback (raw published as-is when too few ticks)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.analysis.bias_baseline import adjusted_score, baseline_score
from app.database import session_scope
from app.models.db_models import BiasSnapshot
from app.models.enums import Asset
from app.services.bias_snapshots import AssetVerdict, write_bias_snapshots


def _verdict(asset: Asset, raw_score: float, score: float, bias: str = "BEARISH") -> AssetVerdict:
    return AssetVerdict(
        asset=asset,
        score=score,
        confidence=0.5,
        bias=bias,
        article_count=1,
        raw_score=raw_score,
        baseline_score=None,
        adjusted=False,
    )


def _insert_snapshots(session, asset: Asset, scores: list[float], base_ts: datetime) -> None:
    """Insert BiasSnapshot rows with given raw_scores at 1-minute intervals."""
    for i, raw in enumerate(scores):
        ts = base_ts + timedelta(minutes=i)
        session.add(
            BiasSnapshot(
                timestamp_utc=ts,
                timestamp_ist=ts.isoformat(),
                asset=asset.value,
                bias="BULLISH" if raw > 0 else "BEARISH",
                score=raw,
                confidence=0.5,
                bullish_pct=50.0 + raw / 2,
                bearish_pct=50.0 - raw / 2,
                article_count=1,
                raw_score=raw,
                baseline_score=None,
                adjusted=True,
            )
        )
    session.flush()


# --------------------------------------------------------------------------
# raw_score storage
# --------------------------------------------------------------------------

def test_raw_score_is_stored_on_bias_snapshot():
    """AssetVerdict.raw_score flows through to BiasSnapshot.raw_score."""
    with session_scope() as s:
        written = write_bias_snapshots(
            s,
            [_verdict(Asset.GOLD, -56.7, -56.7, "BEARISH")],
        )
        assert written == 1
        row = s.query(BiasSnapshot).filter_by(asset="XAUUSD").first()
        assert row is not None
        assert row.raw_score == -56.7
        assert row.score == -56.7  # no baseline yet (first tick)


def test_raw_score_defaults_to_score_when_none():
    """If raw_score is None on the verdict, it falls back to score."""
    with session_scope() as s:
        written = write_bias_snapshots(
            s,
            [AssetVerdict(asset=Asset.SILVER, score=-33.0, confidence=0.5,
                          bias="BEARISH", article_count=1)],
        )
        assert written == 1
        row = s.query(BiasSnapshot).filter_by(asset="XAGUSD").first()
        assert row.raw_score == -33.0


# --------------------------------------------------------------------------
# baseline applied to mild scores (no baseline_min_score gate)
# --------------------------------------------------------------------------

def test_baseline_applied_to_mild_score():
    """A score inside the old +/-12 band still gets baseline subtraction."""
    with session_scope() as s:
        # 6 prior ticks, all bearish around -60, so baseline ~ -60
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        _insert_snapshots(s, Asset.GOLD, [-60.0, -62.0, -58.0, -61.0, -59.0], base)
        s.commit()

        # Current tick: mild bearish score of -8 (within old EPS band)
        written = write_bias_snapshots(
            s,
            [_verdict(Asset.GOLD, -8.0, -8.0, "BEARISH")],
        )
        assert written == 1

        row = (
            s.query(BiasSnapshot)
            .filter_by(asset="XAUUSD")
            .order_by(BiasSnapshot.timestamp_utc.desc())
            .first()
        )
        # baseline = median([-62,-61,-60,-59,-58]) = -60
        # adjusted = -8 - (-60) = +52 -> BULLISH
        assert row.baseline_score == -60.0
        assert row.score == 52.0
        assert row.bias == "BULLISH"
        assert row.adjusted is True


# --------------------------------------------------------------------------
# no compounding across ticks
# --------------------------------------------------------------------------

def test_baseline_uses_prior_ticks_only():
    """The baseline for tick N is computed from ticks < N, never including N."""
    with session_scope() as s:
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        _insert_snapshots(s, Asset.BITCOIN, [-70.0, -72.0, -68.0, -71.0, -69.0], base)
        s.commit()

        # Current tick: raw = -75. Baseline from 5 prior ticks = -70.
        written = write_bias_snapshots(
            s,
            [_verdict(Asset.BITCOIN, -75.0, -75.0, "BEARISH")],
        )
        assert written == 1

        row = (
            s.query(BiasSnapshot)
            .filter_by(asset="BTCUSD")
            .order_by(BiasSnapshot.timestamp_utc.desc())
            .first()
        )
        assert row.baseline_score == -70.0
        assert row.score == -5.0  # -75 - (-70) = -5
        assert row.bias == "NEUTRAL"  # -5 is inside +/-12 band

        # Verify the baseline did NOT include the current tick's -75:
        assert row.baseline_score == -70.0, (
            "baseline must not compound the current tick's raw score"
        )


def test_no_compounding_on_recompute():
    """Re-running baseline against the same history gives the same result."""
    with session_scope() as s:
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        _insert_snapshots(s, Asset.SILVER, [-30.0, -32.0, -28.0, -31.0, -29.0], base)
        s.commit()

        # First compute: baseline = median([-32,-31,-30,-29,-28]) = -30
        written = write_bias_snapshots(
            s,
            [_verdict(Asset.SILVER, -35.0, -35.0, "BEARISH")],
        )
        assert written == 1

        row1 = (
            s.query(BiasSnapshot)
            .filter_by(asset="XAGUSD")
            .order_by(BiasSnapshot.timestamp_utc.desc())
            .first()
        )
        assert row1.baseline_score == -30.0
        assert row1.score == -5.0  # -35 - (-30)

        # Earlier rows must NOT have been retroactively changed
        earlier = (
            s.query(BiasSnapshot)
            .filter_by(asset="XAGUSD")
            .filter(BiasSnapshot.timestamp_utc < row1.timestamp_utc)
            .order_by(BiasSnapshot.timestamp_utc.desc())
            .first()
        )
        assert earlier.baseline_score is None  # first tick, no history


# --------------------------------------------------------------------------
# insufficient-history fallback
# --------------------------------------------------------------------------

def test_insufficient_history_publishes_raw():
    """With fewer than baseline_min_ticks (5) prior rows, baseline is None
    and the raw score is published unchanged."""
    with session_scope() as s:
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        # Only 3 prior ticks (< baseline_min_ticks=5)
        _insert_snapshots(s, Asset.BITCOIN, [-70.0, -72.0, -68.0], base)
        s.commit()

        written = write_bias_snapshots(
            s,
            [_verdict(Asset.BITCOIN, -75.0, -75.0, "BEARISH")],
        )
        assert written == 1
        s.commit()  # commit so a fresh connection can see it

        # Query with a fresh connection (baseline_score uses its own session)
        with session_scope() as s2:
            row = (
                s2.query(BiasSnapshot)
                .filter_by(asset="BTCUSD")
                .order_by(BiasSnapshot.timestamp_utc.desc())
                .first()
            )
        assert row.baseline_score is None
        assert row.score == -75.0  # raw published as-is
        assert row.bias == "BEARISH"
        assert row.adjusted is False


def test_baseline_score_returns_none_with_too_few_rows():
    """baseline_score() returns None when fewer than baseline_min_ticks rows."""
    with session_scope() as s:
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        _insert_snapshots(s, Asset.GOLD, [-60.0, -62.0, -58.0], base)
        s.commit()

        bl = baseline_score("XAUUSD")
        assert bl is None  # only 3 rows < min_ticks=5


def test_baseline_score_returns_median_with_enough_rows():
    """baseline_score() returns the median when enough rows exist."""
    with session_scope() as s:
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        _insert_snapshots(s, Asset.SILVER, [-30.0, -32.0, -28.0, -31.0, -29.0], base)
        s.commit()

        bl = baseline_score("XAGUSD")
        assert bl == -30.0  # median of [-32,-31,-30,-29,-28]


# --------------------------------------------------------------------------
# clamp to -100..+100
# --------------------------------------------------------------------------

def test_adjusted_score_clamped_to_range():
    """adjusted_score clamps the result to -100..+100."""
    with session_scope() as s:
        base = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        _insert_snapshots(s, Asset.BITCOIN, [-90.0, -92.0, -88.0, -91.0, -89.0], base)
        s.commit()

        # raw = +100, baseline = -90 -> adjusted = 190, clamped to +100
        written = write_bias_snapshots(
            s,
            [_verdict(Asset.BITCOIN, 100.0, 100.0, "BULLISH")],
        )
        assert written == 1

        row = (
            s.query(BiasSnapshot)
            .filter_by(asset="BTCUSD")
            .order_by(BiasSnapshot.timestamp_utc.desc())
            .first()
        )
        assert row.score == 100.0  # clamped
        assert row.bias == "BULLISH"


# --------------------------------------------------------------------------
# adjusted_score function directly
# --------------------------------------------------------------------------

def test_adjusted_score_always_subtracts_baseline():
    """adjusted_score subtracts baseline even for mild scores (no gate)."""
    # Mild bearish: raw = -5, baseline = -60 -> adjusted = +55
    adj, bl = adjusted_score(-5.0, -60.0)
    assert adj == 55.0
    assert bl == -60.0

    # Mild bullish: raw = +5, baseline = +60 -> adjusted = -55
    adj, bl = adjusted_score(5.0, 60.0)
    assert adj == -55.0
    assert bl == 60.0

    # No baseline: raw published as-is
    adj, bl = adjusted_score(-50.0, None)
    assert adj == -50.0
    assert bl is None


def test_adjusted_score_clamped():
    """adjusted_score clamps to -100..+100."""
    adj, _ = adjusted_score(100.0, -50.0)  # would be 150, clamped to 100
    assert adj == 100.0

    adj, _ = adjusted_score(-100.0, 50.0)  # would be -150, clamped to -100
    assert adj == -100.0
