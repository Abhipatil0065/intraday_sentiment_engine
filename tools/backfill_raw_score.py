"""
BACKFILL SCRIPT for bias_snapshots.raw_score (dry run by default).

Backfills NULL raw_score rows in bias_snapshots by recovering the unadjusted
raw score from the published score column, then recomputing the baseline and
adjusted score for each row in chronological order (no look-ahead).

Usage:
    python tools/backfill_raw_score.py          # dry run (no changes)
    python tools/backfill_raw_score.py --apply  # apply changes to the DB
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings
from app.analysis.bias_baseline import adjusted_score

EPS = settings.baseline_min_score  # 12.0, same as sentiment_engine.EPS
DB_PATH = BASE_DIR / "data" / "intraday_sentiment.db"


def fetch_null_rows(conn):
    """Return NULL raw_score rows ordered chronologically, per asset."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, asset, timestamp_utc, bias, score, raw_score, baseline_score, adjusted
        FROM bias_snapshots
        WHERE raw_score IS NULL
        ORDER BY asset, timestamp_utc
        """
    )
    return cur.fetchall()


def fetch_prior_rows(conn, asset, before_ts, limit=settings.baseline_window_ticks):
    """Return raw_score values from rows strictly before `before_ts` for `asset`."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT raw_score FROM bias_snapshots
        WHERE asset = ? AND timestamp_utc < ? AND raw_score IS NOT NULL
        ORDER BY timestamp_utc DESC
        LIMIT ?
        """,
        (asset, before_ts, limit),
    )
    return [float(r[0]) for r in cur.fetchall() if r[0] is not None]


def compute_baseline(scores):
    """Median baseline from prior scores, or None if too few."""
    if len(scores) < settings.baseline_min_ticks:
        return None
    return round(statistics.median(scores), 4)


def backfill(dry_run=True):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    rows = fetch_null_rows(conn)
    if not rows:
        print("No NULL raw_score rows to backfill.")
        conn.close()
        return

    print(f"Found {len(rows)} rows with NULL raw_score.")
    print(f"Baseline window: {settings.baseline_window_ticks} ticks, min: {settings.baseline_min_ticks}")
    print(f"EPS (bias floor): {EPS}")
    print()

    # Group by asset for reporting
    by_asset = {}
    for r in rows:
        by_asset.setdefault(r[1], []).append(r)

    print("=== Per-asset NULL row counts ===")
    for asset in sorted(by_asset):
        print(f"  {asset:10s}: {len(by_asset[asset])} rows")
    print()

    # Dry run: compute what each row would look like
    changes = []
    for r in rows:
        row_id, asset, ts, bias, score, raw_score, baseline_score, adjusted = r
        # Recover raw_score from score (non-NEUTRAL rows: payload_score returns raw)
        recovered_raw = float(score) if score is not None else 0.0

        # Compute baseline from prior rows (already processed + existing non-NULL rows)
        prior_scores = fetch_prior_rows(conn, asset, ts)
        baseline = compute_baseline(prior_scores)

        # Apply adjusted_score
        adj_score, _ = adjusted_score(recovered_raw, baseline)
        # Clamp to -100..+100 (adjusted_score already clamps, but be explicit)
        adj_score = max(-100.0, min(100.0, adj_score))

        # Derive bias from adjusted score
        if adj_score >= EPS:
            adj_bias = "BULLISH"
        elif adj_score <= -EPS:
            adj_bias = "BEARISH"
        else:
            adj_bias = "NEUTRAL"

        was_adjusted = baseline is not None

        changes.append({
            "row_id": row_id,
            "asset": asset,
            "ts": ts,
            "old_bias": bias,
            "old_score": score,
            "new_raw": recovered_raw,
            "new_baseline": baseline,
            "new_score": adj_score,
            "new_bias": adj_bias,
            "was_adjusted": was_adjusted,
        })

    # Report
    print("=== DRY RUN: First 20 changes (sample) ===")
    for c in changes[:20]:
        print(
            f"  id={c['row_id']:6d} {c['asset']:10s} {c['ts']} "
            f"bias:{c['old_bias']:8s}->{c['new_bias']:8s} "
            f"score:{c['old_score']:>8.2f}->{c['new_score']:>8.2f} "
            f"raw={c['new_raw']:>8.2f} baseline={c['new_baseline']} "
            f"adjusted={c['was_adjusted']}"
        )

    if len(changes) > 20:
        print(f"  ... and {len(changes) - 20} more rows")

    # Summary
    bias_flips = sum(1 for c in changes if c["old_bias"] != c["new_bias"])
    print()
    print(f"=== Summary ===")
    print(f"  Total rows to update: {len(changes)}")
    print(f"  Rows where bias label would flip: {bias_flips}")
    print(f"  Rows where baseline would be applied: {sum(1 for c in changes if c['was_adjusted'])}")

    # Before/after split per asset (dry run)
    print()
    print("=== Per-asset bias split BEFORE backfill (current DB data) ===")
    for asset in sorted(by_asset):
        cur.execute(
            "SELECT bias, COUNT(*) FROM bias_snapshots WHERE asset=? GROUP BY bias",
            (asset,),
        )
        counts = {r[0]: r[1] for r in cur.fetchall()}
        bull = counts.get("BULLISH", 0)
        bear = counts.get("BEARISH", 0)
        neut = counts.get("NEUTRAL", 0)
        dt = bull + bear
        print(
            f"  {asset:10s}: BULLISH={bull:5d} ({100*bull/dt if dt else 0:5.1f}%) "
            f"BEARISH={bear:5d} ({100*bear/dt if dt else 0:5.1f}%) "
            f"NEUTRAL={neut:5d} dir_total={dt}"
        )

    print()
    print("=== Per-asset bias split AFTER backfill (simulated) ===")
    # Simulate: start from current counts, apply flips
    sim_counts = {}
    for asset in sorted(by_asset):
        cur.execute(
            "SELECT bias, COUNT(*) FROM bias_snapshots WHERE asset=? GROUP BY bias",
            (asset,),
        )
        sim_counts[asset] = {r[0]: r[1] for r in cur.fetchall()}

    for c in changes:
        asset = c["asset"]
        old = c["old_bias"]
        new = c["new_bias"]
        if old != new:
            sim_counts[asset][old] -= 1
            sim_counts[asset][new] = sim_counts[asset].get(new, 0) + 1

    for asset in sorted(by_asset):
        c = sim_counts[asset]
        bull = c.get("BULLISH", 0)
        bear = c.get("BEARISH", 0)
        neut = c.get("NEUTRAL", 0)
        dt = bull + bear
        print(
            f"  {asset:10s}: BULLISH={bull:5d} ({100*bull/dt if dt else 0:5.1f}%) "
            f"BEARISH={bear:5d} ({100*bear/dt if dt else 0:5.1f}%) "
            f"NEUTRAL={neut:5d} dir_total={dt}"
        )

    conn.close()
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill NULL raw_score in bias_snapshots")
    parser.add_argument(
        "--apply", action="store_true",
        help="Apply changes to the database (default: dry run only)",
    )
    args = parser.parse_args()

    changes = backfill(dry_run=not args.apply)

    if args.apply and changes:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        applied = 0
        for c in changes:
            cur.execute(
                """
                UPDATE bias_snapshots
                SET raw_score = ?, baseline_score = ?, score = ?, bias = ?, adjusted = ?
                WHERE id = ?
                """,
                (
                    c["new_raw"],
                    c["new_baseline"],
                    c["new_score"],
                    c["new_bias"],
                    1 if c["was_adjusted"] else 0,
                    c["row_id"],
                ),
            )
            applied += 1
        conn.commit()
        conn.close()
        print(f"\nApplied {applied} row(s) to the database.")
    elif args.apply:
        print("\nNo changes to apply.")
    else:
        print("\nDry run complete. Use --apply to commit changes.")
