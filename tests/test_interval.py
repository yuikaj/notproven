"""The verdict rules. These are the package's only real opinion, so they get
the sharpest tests: every case here is one where the obvious implementation
returns a plausible wrong answer instead of failing.
"""

from __future__ import annotations

import math

import pytest

from notproven import CROSSES, EXCLUDES, NOT_ESTIMATED, Interval, compare


def make(low, high, point=None, **kw):
    return Interval(
        point=point if point is not None else (low + high) / 2,
        ci_low=low, ci_high=high, n_units=10, n_boot=100, n_valid_boot=100, **kw
    )


def test_interval_clearing_zero_excludes_it():
    assert make(0.1, 0.3).verdict() == EXCLUDES
    assert make(-0.3, -0.1).verdict() == EXCLUDES


def test_interval_straddling_zero_crosses_it():
    assert make(-0.1, 0.3).verdict() == CROSSES


def test_touching_the_reference_counts_as_crossing():
    # The boundary belongs to the cautious side: an interval whose endpoint is
    # exactly the reference has not separated the estimate from it.
    assert make(0.0, 0.3).verdict() == CROSSES
    assert make(-0.3, 0.0).verdict() == CROSSES


def test_unestimated_interval_is_not_reported_as_a_null_result():
    """The bug the package exists for.

    A nan interval compared with `>` yields False, so an estimate that could
    not be computed reads as "no significant effect" -- the same answer as a
    genuine null, and indistinguishable from it downstream.
    """
    iv = Interval.unestimated(n_units=10, n_boot=2000)
    assert iv.verdict() == NOT_ESTIMATED
    assert iv.verdict() != CROSSES


def test_asking_for_a_boolean_on_a_missing_interval_raises():
    iv = Interval.unestimated(n_units=10, n_boot=2000)
    with pytest.raises(ValueError, match="not a null result"):
        iv.excludes_reference
    with pytest.raises(ValueError):
        iv.crosses_reference


def test_claimable_is_total_and_false_for_both_failures():
    """The one place the two failures collapse: may I write this down."""
    assert make(0.1, 0.3).claimable() is True
    assert make(-0.1, 0.3).claimable() is False
    assert Interval.unestimated().claimable() is False


def test_mostly_degenerate_resampling_is_not_an_interval():
    """Percentiles over a handful of survivors are two order statistics.

    The survivors are not missing at random either -- they are the draws where
    the statistic happened to be computable, which is a property of the data.
    """
    iv = Interval(point=0.2, ci_low=0.1, ci_high=0.3,
                  n_units=10, n_boot=2000, n_valid_boot=12)
    assert iv.estimated is False
    assert iv.verdict() == NOT_ESTIMATED


def test_enough_survivors_still_counts():
    iv = Interval(point=0.2, ci_low=0.1, ci_high=0.3,
                  n_units=10, n_boot=2000, n_valid_boot=1900)
    assert iv.estimated is True
    assert iv.verdict() == EXCLUDES


def test_reference_moves_the_question_being_asked():
    """An accuracy interval above zero says nothing; above chance says something."""
    acc = make(0.52, 0.61, reference=0.0)
    assert acc.verdict() == EXCLUDES          # true and worthless
    chance = make(0.52, 0.61, reference=0.5)
    assert chance.verdict() == EXCLUDES       # actually beat chance
    at_chance = make(0.47, 0.55, reference=0.5)
    assert at_chance.verdict() == CROSSES


def test_format_is_the_one_report_format():
    assert make(0.098, 0.184, point=0.141).format() == "0.141 [0.098, 0.184]"


def test_format_of_a_missing_interval_does_not_invent_bounds():
    iv = Interval.unestimated()
    assert iv.format() == "not estimated"
    # A point estimate can exist while the interval does not; say so rather
    # than print a bare number that reads as a finished result.
    partial = Interval(point=0.2, ci_low=float("nan"), ci_high=float("nan"),
                       n_units=5)
    assert partial.format() == "0.200 [not estimated]"


def test_as_dict_keeps_the_three_states_apart():
    """A report storing only `excludes_zero: false` has already lost the third."""
    assert Interval.unestimated().as_dict()["verdict"] == NOT_ESTIMATED
    assert make(-0.1, 0.3).as_dict()["verdict"] == CROSSES


def test_as_dict_records_the_confidence_level():
    """Four of the thirteen call sites hard-coded 2.5/97.5 and lost this."""
    assert make(0.1, 0.3, ci_level=80.0).as_dict()["ci_level"] == 80.0


def test_width_and_counts_survive_the_round_trip():
    iv = make(0.1, 0.3, n_obs=None) if False else Interval(
        point=0.2, ci_low=0.1, ci_high=0.3, n_units=10, n_obs=50,
        n_boot=100, n_valid_boot=100,
    )
    d = iv.as_dict()
    assert d["n_units"] == 10 and d["n_obs"] == 50
    assert math.isclose(iv.width, 0.2)


def test_compare_preserves_caller_order():
    """Re-sorting a results table by effect size makes the ranking read as the
    finding. The experimental order is usually the meaningful one."""
    out = compare({
        "baseline": make(0.40, 0.50),
        "treatment": make(0.10, 0.20),
    })
    assert out.splitlines()[0].startswith("baseline")
