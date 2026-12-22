"""Heuristic fallback evaluation and hidden-split regression gate."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.analysis.news_classifier import heuristic_analyze  # noqa: E402

LABELLED_100 = BASE_DIR / "tests" / "golden" / "labelled_100_20261222.jsonl"
BASELINE_PATH = BASE_DIR / "tests" / "golden" / "heuristic_baseline.json"
UNCERTAIN_IDS = {3, 23, 30, 48, 53, 55, 58, 62, 65, 82, 92}


def _load_scorable() -> list[dict]:
    rows = [
        json.loads(line)
        for line in LABELLED_100.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r["id"] not in UNCERTAIN_IDS]


def evaluate_subset(subset: list[dict]) -> dict:
    ok, tot = Counter(), Counter()
    tag_ok, tag_tot = 0, 0
    causes = Counter()
    predictions: dict[str, dict[str, str]] = {}

    for r in subset:
        hid = str(r["id"])
        gold = r["labels"]
        pred = {a.asset.value: a.direction.value for a in heuristic_analyze(r["headline"], "").assets}
        predictions[hid] = pred

        if not gold:
            tot["NONE"] += 1
            dir_preds = {k: v for k, v in pred.items() if v in ("BULLISH", "BEARISH")}
            if not dir_preds:
                ok["NONE"] += 1
            else:
                causes["false_signal_on_none"] += 1
            continue

        for asset, gdir in gold.items():
            tot[asset] += 1
            tag_tot += 1
            if asset in pred:
                tag_ok += 1
            pdir = pred.get(asset, "NONE")
            if pdir == gdir:
                ok[asset] += 1
            else:
                causes[f"{asset}: pred={pdir} gold={gdir}"] += 1

    total_ok = sum(ok.values())
    total_n = sum(tot.values())
    return {
        "total_ok": total_ok,
        "total_n": total_n,
        "accuracy": round(total_ok / total_n, 4) if total_n else 0.0,
        "asset_tagging_accuracy": round(tag_ok / tag_tot, 4) if tag_tot else 0.0,
        "per_asset": {k: {"ok": ok[k], "total": tot[k]} for k in sorted(tot)},
        "causes": dict(causes.most_common(15)),
        "predictions": predictions,
    }


def run_eval(*, save_baseline: bool = False) -> tuple[dict, dict, int]:
    scorable = _load_scorable()
    rng = random.Random(42)
    rng.shuffle(scorable)
    split = int(len(scorable) * 0.70)
    train_res = evaluate_subset(scorable[:split])
    hidden_res = evaluate_subset(scorable[split:])

    print(f"TRAIN (70%): {train_res['total_ok']}/{train_res['total_n']} ({train_res['accuracy']*100:.1f}%) | tagging={train_res['asset_tagging_accuracy']*100:.1f}%")
    for k, v in train_res["per_asset"].items():
        print(f"  {k:<7}: {v['ok']}/{v['total']}")
    print(f"HIDDEN (30%): {hidden_res['total_ok']}/{hidden_res['total_n']} ({hidden_res['accuracy']*100:.1f}%) | tagging={hidden_res['asset_tagging_accuracy']*100:.1f}%")
    for k, v in hidden_res["per_asset"].items():
        print(f"  {k:<7}: {v['ok']}/{v['total']}")

    exit_code = 0
    if save_baseline:
        BASELINE_PATH.write_text(
            json.dumps({"train": train_res, "hidden": hidden_res}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved baseline to {BASELINE_PATH}")
    elif BASELINE_PATH.exists():
        base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        base_hidden_ok = base["hidden"]["total_ok"]
        if hidden_res["total_ok"] < base_hidden_ok:
            print(f"GATE FAIL: hidden score dropped {base_hidden_ok} -> {hidden_res['total_ok']}")
            exit_code = 1
        else:
            print(f"GATE PASS: hidden score {hidden_res['total_ok']}/{hidden_res['total_n']} >= baseline {base_hidden_ok}")
    return train_res, hidden_res, exit_code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()
    _, _, code = run_eval(save_baseline=args.save_baseline)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
