"""Regression tests for golden regression_cases_v2 and context-aware PREP detection."""

from __future__ import annotations

from pathlib import Path
from app.analysis.news_classifier import heuristic_analyze
from app.models.enums import ReportKind
from tools.classification_accuracy_report import evaluate


def test_blockade_no_false_positives_on_medical_or_mining():
    for h in (
        "Doctors warn of nerve blockade complication during knee surgery",
        "Local activists form blockade outside regional copper mine",
    ):
        res = heuristic_analyze(h, "")
        assert not any(a.direction.value in ("BULLISH", "BEARISH") for a in res.assets)


def test_ahead_of_requires_macro_context_for_market_prep():
    r_corp = heuristic_analyze("Company launches new product ahead of annual shareholder meeting", "")
    assert r_corp.report_kind is not ReportKind.PREP

    r_macro = heuristic_analyze("Gold steady ahead of Federal Reserve policy decision", "")
    assert r_macro.report_kind is ReportKind.PREP


def test_regression_cases_v2_accuracy_report_runs():
    rep = evaluate(Path("tests/golden/regression_cases_v2.jsonl"))
    assert rep["cases"] == 32
    assert rep["accuracy"] >= 0.95


def test_single_retailer_earnings_does_not_drive_broad_equity():
    r_single = heuristic_analyze("Retailer beats quarterly earnings estimates and raises guidance", "")
    assert not any(a.direction.value in ("BULLISH", "BEARISH") for a in r_single.assets)

    r_mega = heuristic_analyze("Nvidia beats quarterly earnings estimates and raises guidance", "")
    eq = next((a for a in r_mega.assets if a.asset.value == "EQUITY"), None)
    assert eq is not None and eq.direction.value == "BULLISH"
