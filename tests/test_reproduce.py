import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from reproduce import compare_to_targets, summarize_seeds  # noqa: E402


def test_no_targets_is_not_a_pass():
    assert compare_to_targets({}, {}, 0.02) == ({}, "no_targets")


def test_seeds_are_averaged_and_compared():
    runs = [
        {"checkpoint": "x", "clean_accuracy": 0.90, "shift_brier": {"high": 0.2}},
        {"checkpoint": "y", "clean_accuracy": 0.94, "shift_brier": {"high": 0.4}},
    ]
    summary = summarize_seeds(runs)
    assert summary["clean_accuracy"]["mean"] == pytest.approx(0.92)
    assert summary["shift_brier/high"]["std"] == pytest.approx(0.1414, abs=1e-3)

    assert compare_to_targets(summary, {"clean_accuracy": 0.93}, 0.02)[1] == "pass"
    assert compare_to_targets(summary, {"clean_accuracy": 0.80}, 0.02)[1] == "needs_review"
    assert compare_to_targets(summary, {"missing": 0.80}, 0.02)[1] == "needs_review"
