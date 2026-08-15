"""Clustering, degeneracy, and the failures that produce a believable wrong
interval rather than an error.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from notproven import (
    NOT_ESTIMATED,
    bootstrap_independent_gap,
    REDRAW,
    SKIP,
    bootstrap,
    bootstrap_difference,
    bootstrap_mean,
    bootstrap_paired_gap,
    pooled_mean,
)


def clustered_records(n_units=40, per_unit=5, seed=0):
    """Units whose observations agree perfectly inside a unit.

    The extreme case of what clustering is for: the unit carries one bit of
    information repeated `per_unit` times, so treating the repeats as
    independent inflates the effective sample size by exactly that factor.
    """
    rng = np.random.default_rng(seed)
    return [
        {"item_id": i, "correct": [int(rng.random() < 0.5)] * per_unit}
        for i in range(n_units)
    ]


def test_resampling_units_gives_a_wider_interval_than_resampling_observations():
    """The entire reason the package exists, as an executable claim.

    Flattening the repeats and resampling them independently is the mistake
    being prevented; it must visibly shrink the interval.
    """
    records = clustered_records()
    clustered = bootstrap_mean(records, key="correct", seed=1)

    flat = [{"item_id": i, "correct": [v]}
            for i, r in enumerate(records) for v in r["correct"]]
    naive = bootstrap_mean(flat, key="correct", seed=1)

    assert clustered.n_obs == naive.n_obs          # same data
    assert clustered.n_units * 5 == naive.n_units  # different unit of resampling
    assert clustered.width > naive.width * 1.5


def test_point_estimate_is_unaffected_by_how_the_interval_is_resampled():
    records = clustered_records()
    flat = [{"item_id": i, "correct": [v]}
            for i, r in enumerate(records) for v in r["correct"]]
    assert bootstrap_mean(records, key="correct").point == pytest.approx(
        bootstrap_mean(flat, key="correct").point
    )


def test_seed_reproduces_the_interval():
    # Continuous payload on purpose. With binary observations and 40 identical
    # units the pooled mean lands on one of 41 grid points, and two seeds
    # routinely produce byte-identical percentiles -- which would make the
    # "different seed, different interval" half of this test pass by accident
    # on some seeds and fail on others.
    rng = np.random.default_rng(0)
    recs = [{"item_id": i, "correct": list(rng.random(5))} for i in range(40)]
    a = bootstrap_mean(recs, key="correct", seed=7)
    b = bootstrap_mean(recs, key="correct", seed=7)
    c = bootstrap_mean(recs, key="correct", seed=8)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)
    assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)


def test_a_supplied_generator_continues_rather_than_restarts():
    """Several quantities bootstrapped off one continuing stream.

    judge-audit's rubric module shares a single generator across five per-rubric
    shares, so the second share draws from where the first stopped. Re-seeding
    each one would be a different experiment, and would silently change numbers
    that have been published.
    """
    recs = clustered_records(n_units=30)
    shared = np.random.default_rng(5)
    first = bootstrap_mean(recs, key="correct", rng=shared)
    second = bootstrap_mean(recs, key="correct", rng=shared)

    reseeded_a = bootstrap_mean(recs, key="correct", seed=5)
    reseeded_b = bootstrap_mean(recs, key="correct", seed=5)

    # Same data both times, so re-seeding gives the identical interval twice.
    assert (reseeded_a.ci_low, reseeded_a.ci_high) == (reseeded_b.ci_low, reseeded_b.ci_high)
    # The shared stream does not: the first matches the re-seeded run, the
    # second is drawn from later in the same stream.
    assert (first.ci_low, first.ci_high) == (reseeded_a.ci_low, reseeded_a.ci_high)
    assert (second.ci_low, second.ci_high) != (first.ci_low, first.ci_high)


def test_confidence_level_actually_changes_the_interval():
    """Four call sites hard-coded 2.5/97.5; a `ci` argument that is ignored is
    worse than none, because the reported level would then be a lie."""
    recs = clustered_records()
    wide = bootstrap_mean(recs, key="correct", ci=99.0, seed=3)
    narrow = bootstrap_mean(recs, key="correct", ci=80.0, seed=3)
    assert wide.width > narrow.width
    assert wide.ci_level == 99.0 and narrow.ci_level == 80.0


def test_pooling_weights_units_by_how_much_they_measured():
    """Not a mean of per-unit means: a unit with one usable observation must
    not carry the same weight as one with five."""
    units = [{"item_id": 0, "correct": [1] * 9}, {"item_id": 1, "correct": [0]}]
    assert pooled_mean(units, "correct") == pytest.approx(0.9)
    assert np.mean([1.0, 0.0]) == 0.5  # what averaging the means would give


def test_units_with_no_observations_are_dropped_not_counted():
    recs = clustered_records(n_units=10)
    recs.append({"item_id": 99, "correct": []})
    assert bootstrap_mean(recs, key="correct").n_units == 10


def test_empty_input_reports_not_estimated_rather_than_zero():
    """Zero is a number and would flow downstream as a result."""
    iv = bootstrap_mean([], key="correct")
    assert iv.verdict() == NOT_ESTIMATED
    assert iv.n_units == 0


# --------------------------------------------------------------------------
# Degeneracy: where the two source projects disagreed.
# --------------------------------------------------------------------------


def test_statistic_undefined_on_the_full_sample_short_circuits():
    """Resampling cannot rescue a statistic that is undefined on all the data,
    and spending 2000 draws to discover that wastes the caller's time."""
    calls = []

    def statistic(sample):
        calls.append(len(sample))
        return float("nan")

    iv = bootstrap(list(range(10)), statistic, n_boot=2000)
    assert iv.verdict() == NOT_ESTIMATED
    assert len(calls) == 1


def test_skip_counts_the_usable_resamples_and_refuses_a_thin_interval():
    """judge-audit's resolution: let the nan through, then decline to read an
    interval built from too few survivors."""
    rng = np.random.default_rng(0)

    def flaky(sample):
        return 0.2 if rng.random() < 0.05 else float("nan")

    iv = bootstrap(list(range(20)), lambda s: 0.2, n_boot=10)  # warm, all valid
    assert iv.n_valid_boot == 10

    iv = bootstrap(list(range(20)), flaky, n_boot=200, on_degenerate=SKIP)
    assert iv.n_valid_boot < 200
    assert iv.verdict() == NOT_ESTIMATED


def test_redraw_recovers_an_occasionally_undefined_statistic():
    """prognostic-optimism's resolution: an event-free resample is an artefact
    of resampling, so draw again."""
    # Call 1 is the point estimate, not a resample; it has to succeed or the
    # whole bootstrap short-circuits before any redrawing happens.
    state = {"n": 0}

    def every_other_resample_fails(sample):
        state["n"] += 1
        return float(np.mean(sample)) if state["n"] % 2 else float("nan")

    iv = bootstrap(list(range(30)), every_other_resample_fails,
                   n_boot=100, on_degenerate=REDRAW)
    assert iv.n_valid_boot == 100
    assert iv.estimated


def test_a_point_estimate_survives_when_only_the_interval_fails():
    """Computable on the full sample, undefined on every resample.

    judge-audit's published report carries exactly this shape of field: the
    kappa gap alongside a possibly-degenerate interval. Discarding the point
    estimate would be a second loss on top of the interval, and the verdict
    already refuses to let an unbounded estimate read as a result.
    """
    state = {"n": 0}

    def only_the_full_sample(sample):
        state["n"] += 1
        return 0.42 if state["n"] == 1 else float("nan")

    iv = bootstrap(list(range(10)), only_the_full_sample, n_boot=50)
    assert iv.point == 0.42
    assert iv.n_valid_boot == 0
    assert iv.verdict() == NOT_ESTIMATED
    assert iv.format() == "0.420 [not estimated]"


def test_redraw_terminates_when_the_statistic_can_never_be_computed():
    """prognostic-optimism wraps this in `while True`. On a cohort with no
    events that loop cannot terminate, and a bootstrap that hangs is worse than
    one that reports it could not estimate."""
    state = {"n": 0}

    def never_after_the_first(sample):
        state["n"] += 1
        return 0.5 if state["n"] == 1 else float("nan")

    iv = bootstrap(list(range(10)), never_after_the_first,
                   n_boot=50, on_degenerate=REDRAW, max_redraws=3)
    assert iv.verdict() == NOT_ESTIMATED
    # 1 point estimate + 50 resamples * 4 attempts, and no more.
    assert state["n"] == 1 + 50 * 4


def test_an_unexpected_error_inside_the_statistic_is_not_absorbed():
    """A bug in the caller's statistic must not be laundered into the interval
    as a lost resample. Only exception types the caller names are degenerate."""
    def buggy(sample):
        raise KeyError("typo in a column name")

    with pytest.raises(KeyError):
        bootstrap(list(range(10)), buggy, n_boot=10)


def test_named_exception_types_count_as_degenerate():
    """lifelines raises rather than returning nan on an event-free resample."""
    state = {"n": 0}

    def raises_once(sample):
        state["n"] += 1
        if state["n"] % 3 == 0:
            raise ZeroDivisionError("no admissible pairs")
        return float(np.mean(sample))

    iv = bootstrap(list(range(20)), raises_once, n_boot=60,
                   degenerate_errors=(ZeroDivisionError,))
    assert 0 < iv.n_valid_boot < 60
    assert iv.estimated


def test_rejects_a_nonsense_confidence_level():
    with pytest.raises(ValueError):
        bootstrap(list(range(5)), lambda s: 1.0, ci=100.0)


def test_rejects_an_unknown_degeneracy_policy():
    with pytest.raises(ValueError):
        bootstrap(list(range(5)), lambda s: 1.0, on_degenerate="ignore")


# --------------------------------------------------------------------------
# Paired comparisons.
# --------------------------------------------------------------------------


def test_paired_gap_recovers_a_known_difference():
    left = [{"item_id": i, "correct": [1, 1, 0]} for i in range(50)]
    right = [{"item_id": i, "correct": [1, 0, 0]} for i in range(50)]
    iv = bootstrap_paired_gap(left, right, key="correct")
    assert iv.point == pytest.approx(1 / 3, abs=1e-9)


def test_paired_gap_drops_units_missing_from_either_side():
    """Silently pairing what remains against a different unit set attributes
    the attrition to the condition's effect."""
    left = [{"item_id": i, "correct": [1]} for i in range(5)]
    right = [{"item_id": i, "correct": [0]} for i in range(3)]
    iv = bootstrap_paired_gap(left, right, key="correct")
    assert iv.n_units == 3


def test_paired_gap_with_no_shared_units_is_not_estimated():
    left = [{"item_id": i, "correct": [1]} for i in range(3)]
    right = [{"item_id": i + 100, "correct": [0]} for i in range(3)]
    assert bootstrap_paired_gap(left, right, key="correct").verdict() == NOT_ESTIMATED


def test_paired_beats_unpaired_on_a_shared_unit_set():
    """Comparing two independently drawn intervals throws away the pairing and
    widens the comparison with variance that cancels."""
    rng = np.random.default_rng(0)
    base = rng.random(60)
    left = [{"item_id": i, "correct": [float(b + 0.1)]} for i, b in enumerate(base)]
    right = [{"item_id": i, "correct": [float(b)]} for i, b in enumerate(base)]

    paired = bootstrap_paired_gap(left, right, key="correct", seed=2)
    l = bootstrap_mean(left, key="correct", seed=2)
    r = bootstrap_mean(right, key="correct", seed=2)
    unpaired_width = (l.ci_high - l.ci_low) + (r.ci_high - r.ci_low)
    assert paired.width < unpaired_width / 2


def test_within_unit_difference_measures_against_the_units_own_floor():
    units = [
        {"item_id": i, "disagree": [0.4], "noise_floor": [0.3]} for i in range(40)
    ]
    iv = bootstrap_difference(units, "disagree", "noise_floor")
    assert iv.point == pytest.approx(0.1)
    assert iv.n_units == 40


def test_bare_numbers_work_without_a_key():
    iv = bootstrap_mean([1.0, 0.0, 1.0, 1.0], key=None, seed=0)
    assert iv.point == pytest.approx(0.75)
    assert iv.n_units == 4


# --------------------------------------------------------------------------
# Unpaired comparisons: two conditions measured on different units.
# --------------------------------------------------------------------------


def test_unpaired_gap_recovers_a_known_difference():
    left = [1.0] * 40
    right = [0.5] * 40
    iv = bootstrap_independent_gap(left, right, n_boot=500, seed=0)
    assert iv.point == pytest.approx(0.5)
    assert iv.n_units == 80          # both sides, because neither describes it


def test_unpaired_is_wider_than_paired_on_data_that_supports_pairing():
    """Pairing cancels the variance unit difficulty contributes to both sides.

    Which is exactly why it must not be used when the sides are different
    populations: there is nothing to cancel and nothing to line up.
    """
    rng = np.random.default_rng(0)
    base = rng.random(60)
    left = [{"item_id": i, "correct": [float(b + 0.1)]} for i, b in enumerate(base)]
    right = [{"item_id": i, "correct": [float(b)]} for i, b in enumerate(base)]

    paired = bootstrap_paired_gap(left, right, key="correct", n_boot=500, seed=1)
    unpaired = bootstrap_independent_gap(
        [b + 0.1 for b in base], list(base), n_boot=500, seed=1,
    )
    assert unpaired.width > paired.width * 5


def test_each_side_is_resampled_within_one_draw_not_across_two_runs():
    """Comparing two separately-drawn intervals is a different, wrong thing.

    Two independent runs would give a gap whose spread comes from combining two
    marginals; the interval here comes from the distribution of the difference.
    """
    rng = np.random.default_rng(3)
    left, right = list(rng.random(50)), list(rng.random(50))

    iv = bootstrap_independent_gap(left, right, n_boot=800, seed=0)
    l_only = bootstrap_mean(left, key=None, n_boot=800, seed=0)
    r_only = bootstrap_mean(right, key=None, n_boot=800, seed=0)
    naive = (l_only.ci_high - l_only.ci_low) + (r_only.ci_high - r_only.ci_low)
    assert iv.width < naive


def test_a_custom_reduce_handles_units_that_are_missing_entirely():
    """An item every one of whose replies failed to parse is nan, not zero.

    numpy's nanmean skips those; the default pooled mean would propagate them
    and lose the whole estimate to one unusable item.
    """
    left = [1.0, float("nan"), 1.0, 1.0]
    right = [0.0, 0.0, float("nan"), 0.0]

    default = bootstrap_independent_gap(left, right, n_boot=100, seed=0)
    assert math.isnan(default.point)

    with warnings.catch_warnings():
        # A draw can select only the unusable unit; the next test is about that.
        warnings.simplefilter("ignore", RuntimeWarning)
        skipping = bootstrap_independent_gap(
            left, right, reduce=lambda u: float(np.nanmean(u)), n_boot=100, seed=0,
        )
    assert skipping.point == pytest.approx(1.0)


def test_a_resample_that_is_entirely_missing_is_dropped_not_averaged_in():
    """With nanmean, a draw can select only unusable units.

    numpy returns nan there and warns; the resample has to be dropped, not fed
    into the percentiles. Four units with one unusable makes it happen often
    enough to observe -- at realistic sizes it is rare, which is exactly why it
    would go unnoticed if it were handled wrongly.
    """
    left = [1.0, float("nan"), 1.0, 1.0]
    right = [0.0, 0.0, float("nan"), 0.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice"
        iv = bootstrap_independent_gap(
            left, right, reduce=lambda u: float(np.nanmean(u)),
            n_boot=400, seed=0,
        )

    assert iv.n_valid_boot < 400          # some draws were dropped
    assert iv.n_valid_boot > 300          # but the interval still rests on most
    assert not math.isnan(iv.ci_low) and not math.isnan(iv.ci_high)


def test_an_empty_side_is_not_estimated():
    assert bootstrap_independent_gap([], [1.0, 2.0]).verdict() == NOT_ESTIMATED
    assert bootstrap_independent_gap([1.0], []).verdict() == NOT_ESTIMATED
