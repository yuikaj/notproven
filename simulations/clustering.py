"""What resampling the wrong thing actually costs, measured.

The claim under test is the one `notproven.bootstrap` is built around: when
several observations share a source, resampling the observations instead of the
sources produces an interval that is too narrow. That is easy to assert and easy
to nod along to. This measures it.

The measurement is coverage. Build data whose true value is known by
construction, draw an interval, and check whether it contains the truth. A
correct 95% interval does that 95% of the time. Anything less is a Type I error
rate above the one being claimed on the page -- an interval covering 80% of the
time is a test that rejects a true null 20% of the time while reporting 5%.

Three experiments:

  A  coverage against the strength of the within-item correlation
  B  coverage against sample size, at fixed correlation
  C  the observed width ratio against the design effect that predicts it

C matters because it rules out an artefact. The shortfall in A and B is not a
quirk of this generator: it is the size classical survey statistics says it
should be, which is why the fix is the one it prescribes.

    python simulations/clustering.py            # ~4 minutes
    python simulations/clustering.py --quick    # fewer trials, same shape

Writes results/clustering.json. Every figure in the write-up comes from there;
`tests/test_docs_numbers.py` enforces that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results" / "clustering.json"

#: Nominal coverage of the intervals being compared.
CI_LEVEL = 95.0


def beta_params(mean: float, icc: float):
    """Beta parameters giving a target mean and intraclass correlation.

    For binary observations grouped by item, the ICC works out to ``1/(1+c)``
    where ``c = a + b`` is the concentration: all the between-item variance
    lives in how tightly the per-item rates cluster around the mean. So the
    concentration needed for a target ICC is ``1/icc - 1``.

    ICC 0 means every item has the same underlying rate -- observations are then
    genuinely independent and both bootstraps should agree.
    """
    if icc <= 0:
        c = 1e7  # numerically "all items identical"
    else:
        c = 1.0 / icc - 1.0
    return mean * c, (1.0 - mean) * c


def one_trial(rng, n_items: int, k: int, a: float, b: float, n_boot: int):
    """One dataset, two intervals: resampling items, and resampling answers.

    Returns both intervals. The point estimate is identical either way -- only
    the interval differs, which is what makes the error invisible in a results
    table.
    """
    p = rng.beta(a, b, size=n_items)
    correct = rng.binomial(k, p)                    # per item, out of k
    flat = np.concatenate([
        np.concatenate([np.ones(c), np.zeros(k - c)]) for c in correct
    ])

    tail = (100.0 - CI_LEVEL) / 2.0

    # Clustered: resample items, keeping each item's answers together.
    idx = rng.integers(0, n_items, size=(n_boot, n_items))
    clustered = correct[idx].sum(axis=1) / (k * n_items)

    # Naive: resample answers as if they were independent.
    jdx = rng.integers(0, flat.size, size=(n_boot, flat.size))
    naive = flat[jdx].mean(axis=1)

    return (
        (np.percentile(clustered, tail), np.percentile(clustered, 100 - tail)),
        (np.percentile(naive, tail), np.percentile(naive, 100 - tail)),
    )


def run_condition(n_trials, n_items, k, mean, icc, n_boot, seed):
    """Coverage and mean width for both methods under one configuration."""
    a, b = beta_params(mean, icc)
    rng = np.random.default_rng(seed)

    hits = {"clustered": 0, "naive": 0}
    widths = {"clustered": 0.0, "naive": 0.0}

    for _ in range(n_trials):
        (c_lo, c_hi), (n_lo, n_hi) = one_trial(rng, n_items, k, a, b, n_boot)
        # The truth is the superpopulation mean the items were drawn from, not
        # this sample's average. That is the quantity anyone reporting an
        # accuracy is claiming to estimate: what the model does on questions of
        # this kind, not on these hundred questions specifically.
        hits["clustered"] += int(c_lo <= mean <= c_hi)
        hits["naive"] += int(n_lo <= mean <= n_hi)
        widths["clustered"] += c_hi - c_lo
        widths["naive"] += n_hi - n_lo

    out = {
        "n_trials": n_trials, "n_items": n_items, "replicates": k,
        "mean": mean, "icc": icc, "n_boot": n_boot,
        "design_effect": 1.0 + (k - 1) * icc,
    }
    for method in ("clustered", "naive"):
        out[f"{method}_coverage"] = hits[method] / n_trials
        out[f"{method}_width"] = widths[method] / n_trials
    out["width_ratio"] = out["clustered_width"] / out["naive_width"]
    out["predicted_width_ratio"] = float(np.sqrt(out["design_effect"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--quick", action="store_true", help="400 trials, 200 boot")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    n_trials = 400 if args.quick else args.trials
    n_boot = 200 if args.quick else args.n_boot

    payload = {
        "ci_level": CI_LEVEL,
        "n_trials": n_trials,
        "n_boot": n_boot,
        "seed": args.seed,
        "note": "coverage of a nominal 95% interval; 0.95 is correct behaviour",
    }

    # A: how bad does it get as items differ more from each other?
    print("A: coverage vs within-item correlation (100 items x 5 repeats)")
    payload["by_icc"] = []
    for i, icc in enumerate((0.0, 0.1, 0.3, 0.5, 0.8)):
        row = run_condition(n_trials, 100, 5, 0.6, icc, n_boot, args.seed + i)
        payload["by_icc"].append(row)
        print(f"   ICC {icc:.1f}   clustered {row['clustered_coverage']:.3f}   "
              f"naive {row['naive_coverage']:.3f}   "
              f"width ratio {row['width_ratio']:.2f}")

    # B: does collecting more data fix it?
    print("\nB: coverage vs sample size (ICC 0.5, 5 repeats)")
    payload["by_size"] = []
    for i, n_items in enumerate((50, 100, 200, 400)):
        row = run_condition(n_trials, n_items, 5, 0.6, 0.5, n_boot, args.seed + 50 + i)
        payload["by_size"].append(row)
        print(f"   {n_items:4d} items   clustered {row['clustered_coverage']:.3f}   "
              f"naive {row['naive_coverage']:.3f}")

    # C: does the shortfall match what the design effect predicts?
    print("\nC: observed width ratio vs sqrt(design effect) (ICC 0.3)")
    payload["by_replicates"] = []
    for i, k in enumerate((2, 3, 5, 10)):
        row = run_condition(n_trials, 100, k, 0.6, 0.3, n_boot, args.seed + 100 + i)
        payload["by_replicates"].append(row)
        print(f"   k={k:2d}   observed {row['width_ratio']:.3f}   "
              f"predicted {row['predicted_width_ratio']:.3f}   "
              f"deff {row['design_effect']:.2f}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {RESULTS}")


if __name__ == "__main__":
    main()
