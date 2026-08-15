# Why a clustered bootstrap is not optional

Every experiment in these projects asks the same question several times. A judge
scores the same pair of answers three times; a model answers the same question
under five rubrics; a patient contributes several variants. The answers within
one question are not independent — an easy question is answered correctly three
times, a confusing one wrong three times — and a bootstrap that resamples
*answers* treats those three as three pieces of evidence when they are closer to
one.

The consequence is not a rounding error. It is an interval that is too narrow,
in a direction that always favours the person reporting it: null results become
significant, and nothing anywhere errors.

Everyone nods along to that paragraph. This document measures it instead.

## What is being measured

Coverage. Build data whose true value is known by construction, draw a nominal
95% interval, and check whether it contains the truth. A correct interval does
that 95% of the time. An interval that covers 80% of the time is a test
rejecting a true null 20% of the time while printing "95% CI" next to it.

Items are drawn with per-item success rates from a Beta distribution, so the
within-item correlation (ICC) is a dial: at ICC 0 every item has the same
underlying rate and the answers really are independent; higher values mean items
differ more from each other and the repeats within an item agree more. The truth
being covered is the superpopulation mean — what the model does on questions of
this kind, not on these hundred questions specifically, which is what anyone
reporting an accuracy is claiming to estimate.

Both methods get the *same* data and produce the *same* point estimate. Only the
interval differs, which is exactly why this error survives review: nothing in a
results table looks wrong.

Reproduce with `python simulations/clustering.py` (~4 minutes, no dependencies
beyond numpy). Every figure below comes from `simulations/results/`.

## A. The stronger the correlation, the worse it gets

100 items, 5 repeats each, 2000 trials.

| ICC | clustered | naive | width ratio |
|---|---|---|---|
| 0.0 | 0.948 | 0.949 | 1.00 |
| 0.1 | 0.946 | 0.903 | 1.18 |
| 0.3 | 0.943 | 0.804 | 1.47 |
| 0.5 | 0.952 | 0.761 | 1.73 |
| 0.8 | 0.934 | 0.657 | 2.05 |

The first row is the control and it is the one that makes the rest readable: at
ICC 0 the two methods agree, so the divergence below is the correlation and not
a difference in how the two are implemented.

At ICC 0.8 the naive interval covers 0.657 of the time. That is a test running
at a 34% false positive rate while reporting 5%.

## B. Collecting more data does not fix it

ICC 0.5, 5 repeats, varying the number of items.

| items | clustered | naive |
|---|---|---|
| 50 | 0.942 | 0.752 |
| 100 | 0.943 | 0.745 |
| 200 | 0.940 | 0.734 |
| 400 | 0.950 | 0.742 |

This is the part worth carrying around. Undercoverage is not a small-sample
problem that more data anneals away — the naive interval is at 0.752 with fifty
items and 0.742 with four hundred. Both intervals shrink as items are added;
the naive one shrinks *by the same wrong factor* the whole way down, so it stays
equally wrong about a steadily more precise estimate.

An experiment that responds to a borderline result by collecting twice the data
gets a tighter interval that is no more trustworthy.

## C. The shortfall is the size theory says it is

This rules out the possibility that the first two tables are an artefact of this
particular generator. Classical survey sampling calls the variance inflation
from clustering the **design effect**:

    deff = 1 + (k - 1) × ICC

Standard errors scale with its square root, so a correct interval should be
`sqrt(deff)` times as wide as a naive one. ICC 0.3, varying the repeats:

| repeats | deff | predicted ratio | observed ratio |
|---|---|---|---|
| 2 | 1.30 | 1.140 | 1.139 |
| 3 | 1.60 | 1.265 | 1.259 |
| 5 | 2.20 | 1.483 | 1.481 |
| 10 | 3.70 | 1.924 | 1.915 |

Four configurations, agreement in the third decimal. The gap is not a quirk of
the simulation; it is a quantity with a closed form, which is also why the fix
is not a heuristic.

Note what `deff` says about experimental design: at ICC 0.3, going from 5
repeats to 10 buys a design effect of 3.70 instead of 2.20. Repeats of the same
question are close to free information, and past a point the honest interval
barely moves. Adding *items* is what buys precision.

## Is any of this real, or just a dial I set?

The ICC in the tables above is chosen. The ICC in the data is not.

Estimated from `rag-evidence`'s published per-question records — nine
conditions, three repeats each, using the standard moment estimator with the
sampling component subtracted:

| | ICC |
|---|---|
| lowest condition | 0.767 |
| median | 0.829 |
| highest condition | 0.904 |

Every condition sits at or above the worst row in table A. The median design
effect is 2.66, which means a naive interval in that project would be **61% as
wide** as the correct one — and by table A, would cover well under 70% of the
time while claiming 95%.

That is the argument for `notproven.bootstrap` in one line: on this kind of data,
resampling the wrong thing does not cost a little precision at the margin. It
cuts the interval by nearly 40% in the direction that makes results look
publishable.

Reproduce with `python simulations/observed_icc.py`.

## What to do

Resample the thing that is independent, and be explicit about what that is.

```python
from notproven import bootstrap_mean

# One record per question. The repeats inside a question stay together.
records = [{"item_id": q, "correct": [1, 0, 1]}, ...]
acc = bootstrap_mean(records, key="correct", reference=0.5)
```

For a statistic that is not a mean — a kappa, a concordance index — the same
rule applies to whatever the clusters are:

```python
from notproven import bootstrap

iv = bootstrap(annotation_units, lambda sample: cohen_kappa(sample))
```

Two practical notes from doing this on real projects:

**The unit is a modelling choice, not a detail.** In `judge-audit` a comparison
unit is one question and one pair of answers, judged in both presentation
orders — so the two orders belong to the same cluster, and resampling them
separately would understate the interval for the same reason resampling repeats
does.

**Report both counts.** `Interval` carries `n_units` and `n_obs` because their
ratio is the whole story: a reader who sees only `n_obs` cannot tell whether the
clustering happened at all. In these projects the two differ by a factor of 3,
which is exactly the factor a naive interval helps itself to.
