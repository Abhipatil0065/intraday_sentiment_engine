"""Automated classification accuracy & regression report.

Evaluates the current heuristic classifier on tests/golden/regression_cases_v2.jsonl
and prints overall, per-asset, and per-category accuracy, FP/FN rates, and neutral accuracy.

Usage:
    python tools/classification_accuracy_report.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, ".")
from app.analysis.news_classifier import heuristic_analyze  # noqa: E402
from app.models.enums import Asset  # noqa: E402

ALL_ASSETS = [a.value for a in Asset]


def evaluate(dataset_path: Path) -> dict:
    cases = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_checks = 0
    correct = 0
    fp = 0
    fn = 0
    neut_total = 0
    neut_ok = 0
    by_asset = defaultdict(lambda: Counter())
    by_cat = defaultdict(lambda: Counter())
    failures = []

    for c in cases:
        res = heuristic_analyze(c["title"], "")
        pred_map = {a.asset.value: a.direction.value for a in res.assets}
        exp_map = c.get("expected", {})
        cat = c.get("category", "Other")

        for asset in ALL_ASSETS:
            exp_d = exp_map.get(asset, "NONE")
            pred_d = pred_map.get(asset, "NONE")
            if pred_d == "NEUTRAL":
                pred_cmp = "NONE" if exp_d == "NONE" else "NEUTRAL"
            else:
                pred_cmp = pred_d

            if exp_d == "NONE":
                neut_total += 1
                if pred_d in ("NONE", "NEUTRAL", "MIXED"):
                    neut_ok += 1
                    correct += 1
                    by_asset[asset]["ok"] += 1
                    by_cat[cat]["ok"] += 1
                else:
                    fp += 1
                    by_asset[asset]["fp"] += 1
                    by_cat[cat]["fp"] += 1
                    failures.append((c["id"], asset, exp_d, pred_d, c["title"][:55]))
            else:
                if pred_cmp == exp_d:
                    correct += 1
                    by_asset[asset]["ok"] += 1
                    by_cat[cat]["ok"] += 1
                else:
                    if pred_d in ("NONE", "NEUTRAL", "MIXED"):
                        fn += 1
                        by_asset[asset]["fn"] += 1
                        by_cat[cat]["fn"] += 1
                    else:
                        fp += 1
                        by_asset[asset]["fp"] += 1
                        by_cat[cat]["fp"] += 1
                    failures.append((c["id"], asset, exp_d, pred_d, c["title"][:55]))
            total_checks += 1
            by_asset[asset]["tot"] += 1
            by_cat[cat]["tot"] += 1

    return {
        "cases": len(cases),
        "total_checks": total_checks,
        "correct": correct,
        "accuracy": correct / max(total_checks, 1),
        "fp": fp,
        "fn": fn,
        "neut_ok": neut_ok,
        "neut_total": neut_total,
        "by_asset": dict(by_asset),
        "by_cat": dict(by_cat),
        "failures": failures,
    }


def main() -> None:
    path = Path("tests/golden/regression_cases_v2.jsonl")
    rep = evaluate(path)
    print(f"=== CLASSIFICATION ACCURACY REPORT ({rep['cases']} cases, {rep['total_checks']} asset checks) ===")
    print(f"Overall accuracy : {rep['correct']}/{rep['total_checks']} ({rep['accuracy']*100:.1f}%)")
    print(f"Neutral accuracy : {rep['neut_ok']}/{rep['neut_total']} ({rep['neut_ok']*100/max(rep['neut_total'],1):.1f}%)")
    print(f"False positives  : {rep['fp']}")
    print(f"False negatives  : {rep['fn']}")
    print("\nBy asset:")
    for a in ALL_ASSETS:
        s = rep["by_asset"][a]
        print(f"  {a:6s}: {s['ok']}/{s['tot']} ({s['ok']*100/max(s['tot'],1):5.1f}%) fp={s['fp']} fn={s['fn']}")
    print("\nBy category:")
    for c, s in sorted(rep["by_cat"].items()):
        print(f"  {c:18s}: {s['ok']}/{s['tot']} ({s['ok']*100/max(s['tot'],1):5.1f}%) fp={s['fp']} fn={s['fn']}")
    if rep["failures"]:
        print("\nFailures:")
        for f in rep["failures"]:
            print(f"  {f[0]} {f[1]} exp={f[2]} got={f[3]} | {f[4]}")


if __name__ == "__main__":
    main()
