"""Edge cases the module tests reached only indirectly or not at all.

Added during release preparation, when coverage showed which branches no test
exercised. Each is a case a caller can actually hit: empty input, a typo in a
keyword, a unit that is an object rather than a dict, a ledger with a blank line.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from notproven import Interval, bootstrap_independent_gap, compare, ledger
from notproven.bootstrap import _finite, pooled_mean
from notproven.calibration import CalibrationSummary, expected_calibration_error


def test_non_numeric_and_infinite_values_are_not_estimates():
    assert _finite("not a number") is None
    assert _finite(None) is None
    assert _finite(float("inf")) is None
    assert _finite(0.25) == 0.25


def test_units_may_be_objects_with_the_key_as_an_attribute():
    units = [SimpleNamespace(correct=[1, 0]), SimpleNamespace(correct=[1, 1])]
    assert pooled_mean(units, "correct") == 0.75
    # A unit missing the attribute holds no observations rather than raising.
    assert pooled_mean(units + [SimpleNamespace()], "correct") == 0.75


def test_independent_gap_rejects_a_misspelt_keyword():
    left = [{"correct": [1, 1]}, {"correct": [1, 0]}]
    right = [{"correct": [0, 0]}, {"correct": [1, 0]}]
    with pytest.raises(TypeError, match="n_bot"):
        bootstrap_independent_gap(left, right, "correct", n_bot=100)


def test_calibration_summary_keeps_the_callers_column_name():
    s = CalibrationSummary(n=10, accuracy=0.8, mean_confidence=0.9,
                           overconfidence=0.1, ece=0.1)
    d = s.as_dict(n_key="n_answers")
    assert d["n_answers"] == 10 and "n" not in d


def test_calibration_error_on_nothing_is_nan_not_zero():
    assert math.isnan(expected_calibration_error([], []))


def test_a_clear_interval_reports_excluding_its_reference():
    iv = Interval(point=0.3, ci_low=0.2, ci_high=0.4, ci_level=95.0,
                  n_units=10, n_obs=10, n_boot=100, n_valid_boot=100, reference=0.0)
    assert iv.excludes_reference is True
    assert str(iv) == iv.format()


def test_compare_of_nothing_is_empty():
    assert compare({}) == ""


def test_blank_ledger_lines_are_skipped_not_counted_as_unreadable(tmp_path):
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "a", "m", 1.0, n_calls=10, n_cached=0)
    path.write_text(path.read_text() + "\n\n")
    ledger.record(path, "b", "m", 2.0, n_calls=5, n_cached=0)
    assert len(ledger.read(path)) == 2
    assert ledger.unreadable_lines(path) == 0
