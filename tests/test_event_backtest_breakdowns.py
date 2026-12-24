"""Tests for Batch 3 institutional backtester breakdowns & integrity checks."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone

from tools.event_backtest import _load_prices, compute_breakdown


def test_load_prices_deduplicates_timestamps(tmp_path):
    p = tmp_path / "prices.csv"
    t0 = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_utc", "asset", "price"])
        w.writerow([t0.isoformat(), "XAUUSD", "2600.0"])
        w.writerow([t0.isoformat(), "XAUUSD", "2605.0"])  # duplicate timestamp
    series, dups = _load_prices(str(p))
    assert dups == 1
    assert series["XAUUSD"][1] == [2605.0]


def test_compute_breakdown_hits_misses_neutral_and_missing(tmp_path):
    t0 = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    p = tmp_path / "prices.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_utc", "asset", "price"])
        w.writerow([(t0 + timedelta(minutes=1)).isoformat(), "XAUUSD", "2600.0"])
        w.writerow([(t0 + timedelta(minutes=16)).isoformat(), "XAUUSD", "2610.0"])
    prices, _ = _load_prices(str(p))

    events = [
        ("XAUUSD", "BULLISH", t0.isoformat(), "Reuters", "Central Bank", 0.5, "new", "FED_POLICY"),
        ("XAUUSD", "BEARISH", t0.isoformat(), "Bloomberg", "Central Bank", 0.5, "repeat", "FED_POLICY"),
        ("XAUUSD", "NEUTRAL", t0.isoformat(), "Reuters", "Other", 0.0, "new", ""),
        ("USOIL", "BULLISH", t0.isoformat(), "OilPrice", "Energy", 0.5, "new", "OPEC"),
    ]
    bd = compute_breakdown(events, prices, timedelta(minutes=15), latency_seconds=60)
    xau = bd["asset"]["XAUUSD"]
    assert xau["n"] == 2
    assert xau["bull_hits"] == 1 and xau["bull_n"] == 1
    assert xau["bear_hits"] == 0 and xau["bear_n"] == 1
    assert xau["neutral_n"] == 1
    assert bd["asset"]["USOIL"]["missing_price_n"] == 1
    assert bd["novelty"]["new"]["bull_hits"] == 1
    assert bd["source"]["Reuters"]["bull_hits"] == 1
