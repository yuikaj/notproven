"""notproven.calibration: units, empty input, and agreement with the originals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from notproven import calibration as cal


def _data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    conf = rng.choice([50, 60, 70, 75, 80, 85, 90, 95, 100], size=n).astype(float)
    ok = (rng.random(n) < conf / 100 - 0.1).astype(float)
    return conf, ok


def test_percent_and_probability_agree():
    conf, ok = _data()
    a = cal.summarize(conf, ok, scale=100)
    b = cal.summarize(conf / 100, ok)
    assert a.accuracy == b.accuracy
    for f in ("mean_confidence", "overconfidence", "ece"):
        assert getattr(a, f) == pytest.approx(getattr(b, f), abs=1e-12)


def test_default_bins_follow_the_unit():
    conf, ok = _data()
    assert sum(r["n"] for r in cal.reliability_table(conf, ok, scale=100)) == conf.size
    assert sum(r["n"] for r in cal.reliability_table(conf / 100, ok)) == conf.size
    top = cal.reliability_table(conf / 100, ok)[-1]
    assert top["bin_high"] == 1.0


def test_perfect_calibration_scores_zero():
    conf = np.array([0.8] * 10)
    ok = np.array([1] * 8 + [0] * 2)
    s = cal.summarize(conf, ok)
    assert s.ece == pytest.approx(0.0) and s.overconfidence == pytest.approx(0.0)


def test_empty_input_is_nan_not_zero():
    s = cal.summarize([], [])
    assert s.n == 0 and math.isnan(s.ece) and math.isnan(s.accuracy)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        cal.summarize([0.9, 0.8], [1])


def test_empty_bins_do_not_count_as_perfect():
    # Everything in one bin, 0.95 stated, half right: the gap is 0.45 and the
    # four unused bins must not dilute it.
    conf = np.array([0.95] * 10)
    ok = np.array([1, 0] * 5)
    assert cal.expected_calibration_error(conf, ok) == pytest.approx(0.45)


def test_filtering_curve_coverage():
    rows = cal.filtering_curve([60, 80, 95, 99], [0, 1, 1, 1], scale=100)
    by = {r["threshold"]: r for r in rows}
    assert by[50]["coverage"] == 1.0 and by[90]["n_kept"] == 2
    assert by[90]["accuracy"] == 1.0


def test_bootstrap_overconfidence_skips_unpaired_units():
    units = [
        {"confidence": [90, 90], "correct": [1, 0]},
        {"confidence": [80], "correct": [1, 1]},     # unpaired: dropped
        {"confidence": [], "correct": []},           # empty: dropped
        {"confidence": [70, 100], "correct": [0, 1]},
    ]
    iv = cal.bootstrap_overconfidence(units, scale=100, n_boot=200)
    assert iv.n_units == 2 and iv.n_obs == 4
    assert iv.point == pytest.approx((350 / 4) / 100 - 0.5)


def test_reproduces_the_judge_audit_original_bit_for_bit():
    """The extracted code must match the copy it replaced exactly.

    The original lives in judge-audit's history; a frozen copy of its arithmetic
    is inlined here so this test does not need the sibling checkout.
    """
    conf, ok = _data(1000, seed=7)

    edges = np.asarray((50, 70, 80, 90, 95, 100.01), dtype=float) / 100.0
    c = conf / 100.0
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c >= lo) & (c < hi)
        if m.any():
            ece += m.mean() * abs(c[m].mean() - ok[m].mean())
    mean_conf = float(conf.mean()) / 100.0

    s = cal.summarize(conf, ok, scale=100)
    assert s.ece == float(ece)
    assert s.mean_confidence == mean_conf
    assert s.overconfidence == mean_conf - float(ok.mean())

    units = [{"confidence": list(conf[i:i + 3]), "correct": list(ok[i:i + 3])}
             for i in range(0, 300, 3)]

    def gap(sample):
        cc = np.concatenate([np.asarray(u["confidence"], float) for u in sample])
        kk = np.concatenate([np.asarray(u["correct"], float) for u in sample])
        return float(cc.mean() / 100.0 - kk.mean())

    from notproven import bootstrap
    want = bootstrap(units, gap, n_boot=300, obs_count=lambda u: len(u["correct"]))
    got = cal.bootstrap_overconfidence(units, scale=100, n_boot=300)
    assert (got.point, got.ci_low, got.ci_high) == (want.point, want.ci_low, want.ci_high)
