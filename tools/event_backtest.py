"""Strict anti-look-ahead historical event-study backtester.

Evaluates whether timestamped news sentiment impacts preceded positive or
negative 15m / 1h / 4h forward returns without look-ahead bias.

Usage:
    python tools/event_backtest.py --prices path/to/prices.csv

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


def _load_prices(path: str) -> dict[str, tuple[list[datetime], list[float]]]:
    by_asset: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ts = _parse_ts(row.get("timestamp_utc", ""))
            asset = str(row.get("asset", "")).strip().upper()
            try:
                price = float(row.get("price", ""))
            except (TypeError, ValueError):
                continue
            if ts and asset and price > 0:
                by_asset[asset].append((ts, price))
    out: dict[str, tuple[list[datetime], list[float]]] = {}
    for asset, pts in by_asset.items():
        pts.sort(key=lambda x: x[0])
        out[asset] = ([p[0] for p in pts], [p[1] for p in pts])
    return out


def _price_at_or_after(series: tuple[list[datetime], list[float]], target: datetime) -> float | None:
    times, prices = series
    idx = bisect.bisect_left(times, target)
    if idx >= len(times):
        return None
    return prices[idx]


def main() -> None:
    ap = argparse.ArgumentParser(description="Anti-look-ahead news event backtester")
    ap.add_argument("--prices", default="", help="CSV with timestamp_utc,asset,price")
    ap.add_argument("--db", default=os.path.join("data", "intraday_sentiment.db"))
    ap.add_argument("--latency-seconds", type=int, default=60)
    args = ap.parse_args()

    if not args.prices or not os.path.exists(args.prices):
        print("NO MARKET DATA: supply --prices <csv> with columns timestamp_utc,asset,price.")
        print("Backtest not run — zero fake results generated.")
        return

    prices = _load_prices(args.prices)
    tmp = os.path.join(tempfile.gettempdir(), "event_backtest_copy.db")
    shutil.copy2(args.db, tmp)

    con = sqlite3.connect(tmp)
    cur = con.cursor()
    cur.execute("""
        SELECT ai.asset, ai.direction, na.published_at_utc, na.source, na.category, ai.final_weight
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
            hits = total = 0
            for asset, direction, pub_raw, _src, _cat, fw in subset:
                if direction == "NEUTRAL" or not fw or fw <= 0:
                    continue
                ser = prices.get(asset)
                pub_ts = _parse_ts(pub_raw)
                if not ser or not pub_ts:
                    continue
                entry_ts = pub_ts + timedelta(seconds=args.latency_seconds)
                p0 = _price_at_or_after(ser, entry_ts)
                p1 = _price_at_or_after(ser, entry_ts + delta)
                if p0 is None or p1 is None:
                    continue
                ret = (p1 - p0) / p0
                total += 1
                if (direction == "BULLISH" and ret > 0) or (direction == "BEARISH" and ret < 0):
                    hits += 1
            if total == 0:
                print(f"  {h_name}: insufficient overlapping price data")
            else:
                print(f"  {h_name}: hit_rate={hits}/{total} ({hits*100/total:.1f}%)")


if __name__ == "__main__":
    main()
