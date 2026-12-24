"""Strict anti-look-ahead historical event-study backtester with breakdowns.

Evaluates whether timestamped news sentiment impacts preceded positive or
negative 15m / 1h / 4h forward returns without look-ahead bias.

NOTE: Directional accuracy is NOT profitability. No spread, slippage, or fee
model is included here.

Usage:
    python tools/event_backtest.py --prices path/to/prices.csv [--breakdown]

Expected prices CSV columns:
    timestamp_utc,asset,price
"""

from __future__ import annotations

import argparse
import bisect
import csv
import os
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone


def _parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _load_prices(path: str) -> tuple[dict[str, tuple[list[datetime], list[float]]], int]:
    """Load and validate CSV prices; deduplicate ``(asset, timestamp_utc)`` keeping latest."""
    by_asset: dict[str, dict[datetime, float]] = defaultdict(dict)
    dup_count = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ts = _parse_ts(row.get("timestamp_utc", ""))
            asset = str(row.get("asset", "")).strip().upper()
            try:
                price = float(row.get("price", ""))
            except (TypeError, ValueError):
                continue
            if ts and asset and price > 0:
                if ts in by_asset[asset]:
                    dup_count += 1
                by_asset[asset][ts] = price
    out: dict[str, tuple[list[datetime], list[float]]] = {}
    for asset, mapping in by_asset.items():
        pts = sorted(mapping.items(), key=lambda x: x[0])
        out[asset] = ([p[0] for p in pts], [p[1] for p in pts])
    return out, dup_count


def _price_at_or_after(series: tuple[list[datetime], list[float]], target: datetime) -> float | None:
    times, prices = series
    idx = bisect.bisect_left(times, target)
    if idx >= len(times):
        return None
    return prices[idx]


def compute_breakdown(
    events: list[tuple],
    prices: dict[str, tuple[list[datetime], list[float]]],
    delta: timedelta,
    latency_seconds: int = 60,
) -> dict[str, dict[str, dict[str, int]]]:
    """Compute directional accuracy & counts grouped by asset, category, source, and novelty.

    Each event tuple: (asset, direction, pub_raw, source, category, final_weight, novelty, event_type)
    """
    dims = ("asset", "category", "source", "novelty")
    stats: dict[str, dict[str, dict[str, int]]] = {d: defaultdict(lambda: {
        "n": 0, "hits": 0, "bull_n": 0, "bull_hits": 0,
        "bear_n": 0, "bear_hits": 0, "neutral_n": 0, "missing_price_n": 0,
    }) for d in dims}

    for row in events:
        asset, direction, pub_raw, src, cat, fw = row[:6]
        novelty = row[6] if len(row) > 6 and row[6] else "unknown"
        event_type = row[7] if len(row) > 7 and row[7] else (cat or "unknown")
        keys = {
            "asset": str(asset or "unknown"),
            "category": str(event_type or "unknown"),
            "source": str(src or "unknown"),
            "novelty": str(novelty or "unknown"),
        }
        if direction == "NEUTRAL":
            for dim, k in keys.items():
                stats[dim][k]["neutral_n"] += 1
            continue
        if not fw or fw <= 0:
            continue
        ser = prices.get(asset)
        pub_ts = _parse_ts(pub_raw)
        if not ser or not pub_ts:
            for dim, k in keys.items():
                stats[dim][k]["missing_price_n"] += 1
            continue
        entry_ts = pub_ts + timedelta(seconds=latency_seconds)
        p0 = _price_at_or_after(ser, entry_ts)
        p1 = _price_at_or_after(ser, entry_ts + delta)
        if p0 is None or p1 is None:
            for dim, k in keys.items():
                stats[dim][k]["missing_price_n"] += 1
            continue
        ret = (p1 - p0) / p0
        is_hit = (direction == "BULLISH" and ret > 0) or (direction == "BEARISH" and ret < 0)
        for dim, k in keys.items():
            b = stats[dim][k]
            b["n"] += 1
            if is_hit:
                b["hits"] += 1
            if direction == "BULLISH":
                b["bull_n"] += 1
                if is_hit:
                    b["bull_hits"] += 1
            elif direction == "BEARISH":
                b["bear_n"] += 1
                if is_hit:
                    b["bear_hits"] += 1
    return {d: dict(v) for d, v in stats.items()}


def _print_breakdown(title: str, bd: dict[str, dict[str, dict[str, int]]]) -> None:
    print(f"  -- Breakdown: {title} --")
    for dim, groups in bd.items():
        if not groups:
            continue
        print(f"    [{dim}]")
        for k, b in sorted(groups.items(), key=lambda kv: -kv[1]["n"])[:10]:
            acc = f"{b['hits']*100/b['n']:.1f}%" if b["n"] > 0 else "n/a"
            print(
                f"      {k:22s} n={b['n']:4d} acc={acc:6s} "
                f"bull={b['bull_hits']}/{b['bull_n']} bear={b['bear_hits']}/{b['bear_n']} "
                f"neut={b['neutral_n']} miss={b['missing_price_n']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Anti-look-ahead news event backtester")
    ap.add_argument("--prices", default="", help="CSV with timestamp_utc,asset,price")
    ap.add_argument("--db", default=os.path.join("data", "intraday_sentiment.db"))
    ap.add_argument("--latency-seconds", type=int, default=60)
    ap.add_argument("--breakdown", action="store_true", help="Print asset/category/source/novelty tables")
    args = ap.parse_args()

    if not args.prices or not os.path.exists(args.prices):
        print("NO MARKET DATA: supply --prices <csv> with columns timestamp_utc,asset,price.")
        print("Backtest not run — zero fake results generated.")
        return

    prices, dup_count = _load_prices(args.prices)
    print(f"Loaded price series for {len(prices)} assets (deduplicated {dup_count} duplicate timestamps).")
    print("DISCLAIMER: Directional accuracy is NOT profitability (no spread/slippage/fees).")

    tmp = os.path.join(tempfile.gettempdir(), "event_backtest_copy.db")
    shutil.copy2(args.db, tmp)

    con = sqlite3.connect(tmp)
    cur = con.cursor()
    cur.execute("""
        SELECT ai.asset, ai.direction, na.published_at_utc, na.source, na.category,
               ai.final_weight, ai.novelty, ai.event_type
        FROM asset_impact ai
        JOIN news_article na ON na.id = ai.article_id
        WHERE ai.direction IN ('BULLISH', 'BEARISH', 'NEUTRAL')
          AND na.published_at_utc IS NOT NULL
        ORDER BY na.published_at_utc ASC
    """)
    events = cur.fetchall()
    con.close()

    horizons = [("15m", timedelta(minutes=15)), ("1h", timedelta(hours=1)), ("4h", timedelta(hours=4))]
    split_idx = int(len(events) * 0.7)
    for label, subset in (("TRAIN (first 70%)", events[:split_idx]), ("OOS (last 30%)", events[split_idx:])):
        print(f"\n=== {label} ({len(subset)} events) ===")
        for h_name, delta in horizons:
            bd = compute_breakdown(subset, prices, delta, latency_seconds=args.latency_seconds)
            tot_n = sum(v["n"] for v in bd["asset"].values())
            tot_h = sum(v["hits"] for v in bd["asset"].values())
            if tot_n == 0:
                print(f"  {h_name}: insufficient overlapping price data")
            else:
                print(f"  {h_name}: hit_rate={tot_h}/{tot_n} ({tot_h*100/tot_n:.1f}%)")
            if args.breakdown and tot_n > 0:
                _print_breakdown(f"{label} {h_name}", bd)


if __name__ == "__main__":
    main()
