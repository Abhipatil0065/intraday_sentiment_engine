"""Heuristic regression gate test against saved hidden-split baseline."""

from __future__ import annotations

from tools.heuristic_eval import run_eval


def test_heuristic_hidden_split_gate():
    _, _, code = run_eval(save_baseline=False)
    assert code == 0, "Hidden-split heuristic score dropped below baseline!"
