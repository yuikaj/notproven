"""The floor is the point: every test here is about not reporting a raw rate as
if it were an effect, or a missing rate as if it were zero.
"""

from __future__ import annotations

import math

import pytest

from notproven.disagreement import (
    Rate,
    between_rate,
    between_rate_across,
    excess,
    pair_rate,
    within_rate,
)


def test_the_floor_comes_from_repeats_of_one_condition():
    """Pairs form inside a group, never across. Two repeats of A are compared
    with each other and never with B."""
    # A is perfectly stable, B flips once in three pairs.
    floor = within_rate([["x", "x", "x"], ["y", "y", "z"]])
    assert floor.n_pairs == 6          # 3 within A, 3 within B
    assert floor.disagree == pytest.approx(2 / 6)


def test_pooling_weights_conditions_by_how_much_they_measured():
    """A condition with five usable answers says more about the floor than one
    with two, so pairs are pooled rather than averaged over groups."""
    pooled = within_rate([["x", "x", "x", "x"], ["y", "z"]])
    assert pooled.n_pairs == 7                      # 6 + 1
    assert pooled.disagree == pytest.approx(1 / 7)  # not the mean of 0 and 1


def test_between_compares_every_answer_across_the_two_conditions():
    r = between_rate(["a", "a"], ["a", "b"])
    assert r.n_pairs == 4
    assert r.disagree == pytest.approx(2 / 4)


def test_unparseable_answers_are_dropped_not_counted_as_disagreements():
    """A reply that failed to parse is a measurement failure, not a changed
    opinion. Counting it as a difference inflates every rate on the page."""
    r = within_rate([["x", None, "x"]])
    assert r.n_pairs == 1 and r.disagree == 0.0
    assert r.n_dropped == 1


def test_the_dropped_count_is_reported_so_attrition_cannot_pass_as_instability():
    r = between_rate(["a", None, None], [None, "b"])
    assert r.n_dropped == 3
    assert r.n_pairs == 1


def test_no_pairs_is_not_zero_disagreement():
    """An item with one usable answer supports no comparison at all. A zero
    there would enter a mean as perfect agreement."""
    r = within_rate([["only-one"]])
    assert r.n_pairs == 0
    assert math.isnan(r.disagree)
    assert r.measured is False


def test_an_empty_input_is_unmeasured_rather_than_agreeing():
    assert not within_rate([]).measured
    assert not between_rate([], ["a"]).measured
    assert not pair_rate([]).measured


def test_excess_is_the_effect_and_the_raw_rate_is_not():
    """Moving disagreement from 0.140 to 0.170 is a 0.030 effect, not a 0.170
    one. Reporting the raw rate is how these get overstated."""
    floor = Rate(0.140, n_pairs=100)
    across = Rate(0.170, n_pairs=100)
    assert excess(across, floor) == pytest.approx(0.030)


def test_excess_refuses_to_subtract_a_floor_that_was_never_measured():
    """Returning the raw rate there would be the overstatement this module
    exists to prevent, and it would arrive looking like a measured effect."""
    across = Rate(0.170, n_pairs=100)
    unmeasured = Rate(float("nan"), n_pairs=0)
    assert math.isnan(excess(across, unmeasured))
    assert math.isnan(excess(unmeasured, across))


def test_across_several_conditions_pools_every_pairing():
    groups = {"v1": ["a"], "v2": ["b"], "v3": ["b"]}
    r = between_rate_across(groups)
    assert r.n_pairs == 3                       # v1v2, v1v3, v2v3
    assert r.disagree == pytest.approx(2 / 3)


def test_only_the_named_conditions_are_compared():
    """Rewordings that ask the same thing and rubrics that ask opposite things
    are different questions over the same records."""
    groups = {"same_a": ["x"], "same_b": ["x"], "opposed": ["y"]}
    same = between_rate_across(groups, keys=["same_a", "same_b"])
    assert same.n_pairs == 1 and same.disagree == 0.0

    opposed = between_rate_across(groups, keys=["same_a", "opposed"])
    assert opposed.disagree == 1.0


def test_a_missing_condition_is_skipped_rather_than_raising():
    """An item can lose a condition entirely when every reply is unparseable."""
    groups = {"v1": ["a"], "v2": ["b"]}
    assert between_rate_across(groups, keys=["v1", "v2", "absent"]).n_pairs == 1


def test_verdicts_are_compared_as_values_not_as_slots():
    """Stored as winner names, so "the first one won" under two different
    orderings is a genuine agreement rather than a textual match."""
    assert between_rate(["model_a"], ["model_a"]).disagree == 0.0
    assert between_rate(["model_a"], ["model_b"]).disagree == 1.0


def test_as_dict_carries_the_counts():
    d = within_rate([["x", None, "y"]]).as_dict()
    assert d == {"disagree": 1.0, "n_pairs": 1, "n_dropped": 1}
