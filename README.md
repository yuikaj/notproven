# notproven

Evaluation groundwork extracted from three projects that each wrote it once.

Named for the third verdict a Scottish jury can return. Every module here has
one — an interval that could not be estimated, a checklist item with no evidence
behind it, a run whose cost is gone, a figure that traces to no result file.
None of them is a negative result, and none of them is allowed to arrive looking
like one.

`judge-audit`, `rag-evidence` and `prognostic-optimism` were built separately,
for different domains, months apart. Each of them independently needed a
bootstrap that resamples clusters rather than observations, a rule for what an
interval permits you to claim, and a record of spend that survives a cached
re-run. None of them knew about the others. That is the argument for this
package: the need was discovered three times before it was factored out once.

**Status.** All six pieces the survey identified are extracted, and all three
source projects have been moved onto them. 358 published values reproduce
exactly, plus two of `prognostic-optimism`'s report files byte-for-byte. The API
has stopped moving, which is what the distribution name was waiting on.

Fourteen bootstrap call sites in the source projects still carry their own copy.
They are mechanical duplicates of sites already migrated, not unsupported
shapes.

## Does it reproduce?

This is the acceptance test the package is judged by. Extracted code is only
correct if the projects it came from still produce the numbers they published,
to the last digit.

**`rag-evidence`** — every interval it published, 22 of them, 110 individual
values, recomputed through the back-filled code:

```
compared 197 published values through the back-filled code
every published value reproduces exactly
```

**`judge-audit`** — 89 published values across three modules, exact: the kappa
gap with its degeneracy accounting, the order-instability and slot-preference
intervals, and the rubric sensitivity arms with their positive control. The
rubric check replays judgments from the on-disk cache and probes it first,
skipping rather than risk paying for a fresh model call.

Both checks read raw records straight out of `reports/*.json`: no model calls,
no re-run, no cache. `rag-evidence`'s runs as part of the suite (`pytest -m
backfill`) and skips when the sibling repository is not checked out.

The rule around these matters more than the result: a digit that moves is a
**finding**. It means one of the two implementations is wrong, and which one has
to be established and written down before either changes. Aligning the new code
to the old until the diff disappears would discard the one signal this test
exists to raise.

## What the survey found

Grepping the five repositories for existing implementations, before writing any
new code:

| Piece | Written | Where |
|---|---|---|
| Clustered bootstrap | **22 times** across 5 repos | `judge-audit` (16), `rag-evidence` (3), `prognostic-optimism` (1), `scrna-agent` (1), `movielens-ranker` (1) |
| Spend ledger | 3 times | `rag-evidence` (append-only), `judge-audit` (overwritable, and it lost its running total to exactly that), `scrna-agent` |
| Noise-floor measurement | 3 times, three shapes | `judge-audit` ×2, `rag-evidence` |
| Number provenance audit | once | `rag-evidence` |
| Self-filling checklist | once | `prognostic-optimism` |
| Calibration (ECE, overconfidence) | twice, identical | `judge-audit`, `rag-evidence` |

They returned the point estimate under at least eleven different field names —
`point`, `mean`, `kappa_gap`, `excess`, `excess_from_order`, `share`, `shift`,
`difference`, `accuracy`, `family_gap`, `general_minus_biomedical`. Several
hard-coded the 2.5 and 97.5 percentiles, so the confidence level was not
recoverable from the result at all. Some reported whether the interval excluded
zero and most did not.

Counting this took three passes, which is itself part of the argument.

Grepping for function definitions found thirteen. That undercounted by half:
`position.py` and `selfpref.py` name their bootstraps after what they measure
rather than after the method, so a grep for "bootstrap" walks past them, and
several functions compute more than one interval.

Recounting by `np.percentile` calls gave about twenty-seven, which *over*counted.
Five of `prognostic-optimism`'s six were not bootstraps at all: they take
percentiles of twenty-five genuinely repeated train/test splits. That is an
empirical distribution measured directly, not a resampling approximation of one,
and replacing it with a bootstrap would have changed what the number means. Only
`bootstrap_c_index` there resamples.

The honest count is sites that **resample** to produce a pair of CI endpoints:
twenty-two. Duplication that takes three attempts to count is duplication nobody
was tracking.

The inconsistency is not a tidiness complaint. Eleven names for one quantity is
eleven chances for a report to be assembled from the wrong field, and a
confidence level that cannot be recovered from a result is a number nobody can
check. It is the reason the `Interval` type below carries its level, its
reference and its verdict rather than leaving each caller to re-derive them.

## How much does resampling the wrong thing actually cost?

Enough that it is worth measuring rather than asserting.
[docs/why-clustered-bootstrap.md](docs/why-clustered-bootstrap.md) runs the
coverage simulation: build data whose true value is known, draw a nominal 95%
interval, count how often it contains the truth.

At an intraclass correlation of 0.8, resampling answers instead of items covers
**0.657** of the time while printing "95% CI" — a 34% false positive rate. More
data does not help: the naive interval sits at 0.752 with fifty items and 0.742
with four hundred, so it stays equally wrong about a steadily more precise
estimate. And the shortfall matches the design effect `1 + (k-1)·ICC` to the
third decimal across four configurations, which is what rules out a quirk of the
generator.

The dial is chosen; the data is not. Estimated from `rag-evidence`'s published
per-question records, the ICC across nine conditions runs **0.767 to 0.904**,
median 0.829 — every one at or above the worst row in that table. A naive
interval there would be 61% as wide as the correct one.

Both simulations are reproducible in about four minutes with numpy and nothing
else (`make simulate`), and the write-up's figures are held to the package's own
provenance check.

## The one opinion this package holds

An interval answers a yes/no question, so the obvious API is a boolean. That
boolean is a trap.

A bootstrap can fail to produce an interval at all. Cohen's kappa is undefined
when a resample degenerates to a single label; concordance is undefined when a
resample contains no events. Those return `nan`, and `nan > 0` is `False`, so
`excludes_zero` reads `False` for an estimate that was never computed — the same
answer it gives for a genuine null result, and indistinguishable from it
downstream. The number that could not be measured gets published as "no
significant effect".

So the verdict has three states:

```python
iv.verdict()   # "excludes" | "crosses" | "not estimated"
```

and the boolean accessor raises rather than answer for the third:

```python
iv.excludes_reference   # ValueError: not a null result; the statistic was
                        # undefined on the resampled data
```

This is deliberately the same shape as the checklist verdicts in
`notproven.checklist`, extracted from `prognostic-optimism` — pass, flag,
**not assessable**. Both
refuse to let missing evidence pass as a negative result.

## Usage

Not on PyPI yet. Install from a checkout with `pip install -e .`; the full
reference is [docs/api.md](docs/api.md), generated from the code.

```python
from notproven import bootstrap, bootstrap_mean, bootstrap_paired_gap

# One record per question; the repeats inside a question are correlated.
records = [{"item_id": q, "correct": [1, 0, 1]}, ...]

acc = bootstrap_mean(records, key="correct", reference=0.5)
print(acc.format())      # 0.581 [0.542, 0.618]
print(acc.verdict())     # "excludes"  -- beat chance, not merely beat zero

gap = bootstrap_paired_gap(with_evidence, without_evidence, key="correct")
if gap.claimable():
    ...
```

For a statistic that is not a mean — a kappa, a concordance index — supply it:

```python
iv = bootstrap(units, lambda sample: cohen_kappa(sample), n_boot=2000)
```

### Degenerate resamples

The two source projects resolved this in opposite directions, so it is an
argument rather than a default:

- `on_degenerate="skip"` (default, from `judge-audit`) lets the undefined
  resample through, counts the survivors, and refuses to read an interval built
  from too few of them.
- `on_degenerate="redraw"` (from `prognostic-optimism`) draws again, on the
  grounds that an event-free resample is an artefact of resampling rather than a
  fact about the cohort.

What was *not* carried over is `prognostic-optimism`'s unbounded `while True`
around the redraw. On a cohort with no events that loop cannot terminate, and a
bootstrap that hangs is worse than one that reports it could not estimate.
Redraws are capped and exhausting the cap counts as degenerate.

A statistic that raises instead of returning `nan` (`lifelines` divides by zero
on an event-free resample) can name those types via `degenerate_errors=`.
Anything not named propagates: a bug inside the caller's statistic must not be
laundered into the interval as a lost resample.

## The ledger, and the three states of a spend record

The second piece, and it has the same shape as the first: a record with two
states where it needs three.

The failure it prevents leaves no trace. Each report stores the cost of the run
that wrote it, correct exactly once — re-run the experiment, every answer comes
from cache, the run costs nothing, and the field is overwritten with `0.0`. The
individual answers were never priced, so the real figure is gone. Nothing
errors. The results file simply says the experiment was free.

`judge-audit` lost three runs that way, 2150 calls. `rag-evidence` lost two more
before it started appending, and reconstructed them from a neighbouring run's
per-call rate. So a spend record has three honest states:

| state | means |
|---|---|
| measured | someone observed this number |
| `estimated=True` | reconstructed, with a note saying how |
| `unrecoverable=True` | the run happened and cost something; the amount is gone |

`total()` keeps them apart. Merging estimates into the headline reports a figure
nobody observed — `rag-evidence`'s ledger is `$13.17` of which `$6.20`, 47%, is
reconstruction. And where runs are unrecoverable the headline is a **lower
bound**, which `format_total` says out loud:

```
at least $20.04 recorded across 7 runs; 3 run(s) totalling 2150 calls have no
recoverable price
```

Recording those three as `0.0` would have been a false number that lowers the
total; omitting them would have hidden that the total is incomplete. An estimate
without a note is refused outright, because a reconstruction nobody can retrace
is not evidence.

## The noise floor

Ask a judge the same question twice and it sometimes answers differently. That
rate is the floor, and every other comparison has to be read against it: an
experiment that moves disagreement from 14% to 17% has found a 3% effect, not a
17% one. Reporting the raw rate as the effect is the most common way these
measurements get overstated, and it happens because the floor usually is not
measured at all.

Four sites in `judge-audit` computed it, differing only in how observations are
grouped — repeats of one prompt versus the opposite presentation order; repeats
under one rubric versus two rubrics that ask the same thing in different words,
or opposite things; annotators who saw the same order versus opposite ones. In
all four, *within* a group is the floor and *between* groups is the floor plus
whatever the manipulation did.

```python
floor  = within_rate(groups.values())        # repeats of identical conditions
effect = between_rate(same_order, flipped)   # floor + whatever changed
excess(effect, floor)                        # nan if either is unmeasured
```

Two rules are enforced rather than left to the caller. Unparseable answers are
dropped and counted, because a reply that failed to parse is a measurement
failure and not a changed opinion — and `n_dropped` keeps a condition that lost
its answers from looking like one that disagreed a lot. And a rate over zero
pairs is `nan`, never `0.0`: an item with one usable answer supports no
comparison, and a zero there would enter a mean as perfect agreement.

**What was deliberately not built.** The original plan for this module included
a helper that calls something N times to measure its floor. All four real sites
compute the rate from data that already exists, so that helper would have been
built for a caller who does not exist yet. It is the kind of generality this
package is specifically trying not to accumulate.

## One rule, two modules

The checklist engine and the interval verdict are the same idea applied twice,
which is the clearest sign the extraction found something real rather than
merely deduplicating code.

| | absence of evidence arrives as | and is reported as |
|---|---|---|
| `Interval` | a bootstrap that could not be estimated | `not estimated`, and the boolean accessor **raises** |
| `Checklist` | an item whose evidence was not supplied | `not assessable`, and it is **never** a pass |

Both refuse the same failure: a gap in the evidence presenting itself as a
negative result. A checklist that reads "we did not measure this" as "this is
fine" launders the omission into a tick; an interval that returns `False` for
"could not be computed" launders it into a null result. Neither is allowed here.

The engine also separates a gap from a misconfiguration. An item requiring a
field the evidence does not define at all raises, rather than reporting `not
assessable` forever — a typo in a field name would otherwise be
indistinguishable from an honest "we did not measure that", and it would keep
looking like one no matter what anyone supplied.

## What the provenance audit found when it was pointed at all three

Write-up tables are typed by hand from the reports. That is fine until a result
changes: an experiment is re-run, one number is updated, a second number derived
from it is not, and nothing errors — the stale figure is the right shape, sits
in the right column, and is wrong. `rag-evidence` built this check after losing
a `+0.735` that should have been `+0.713`.

Extracting it made it cheap to run on the two projects that never had it. 589
figures across six documents:

| Project | Figures | Untraceable |
|---|---|---|
| `rag-evidence` | 199 | 0 |
| `judge-audit` | 271 | 1 |
| `prognostic-optimism` | 119 | 4 |

**No wrong numbers.** All five were checked by hand and all five are correct.
What they are is *unsourced*, and in two different ways worth telling apart.

`judge-audit`'s is a superseded value, quoted deliberately: "−0.034 became
−0.033". The current figure is in the reports; the older one is the point of the
sentence. That belongs on the allowlist, with the reason written down.

`prognostic-optimism`'s four are **hand-computed differences** between two
reported values — "going from 10 genes to 100 adds 0.103". Correct today, and
nothing would have noticed if a re-run had moved the values underneath them. So
rather than allowlisting them as exceptions, that project's test now recomputes
the arithmetic from the reports. Four hand-derived figures became four checked
ones.

Writing one of those assertions the strong way also surfaced something the prose
had blurred: the site-stratified cost is 0.0036, 0.0031 and 0.0032 across the
three signature sizes, so the quoted `0.003` is one of the three rather than all
of them.

## Back-fill status

| Project | Status | Published values reproduced |
|---|---|---|
| `rag-evidence` | 3 / 3 sites | **197 / 197, exact** |
| `judge-audit` | 16 / 16 sites | **102 / 102, exact** |
| `prognostic-optimism` | 1 / 1 site | **72 / 72, exact** |
| **total** | **all 20** | **371 / 371** |

None of the three source projects still contains a second implementation of the
estimator. The two remaining copies, in `scrna-agent` and `movielens-ranker`,
were found by the survey but those projects were never in scope for the
back-fill.

Every branch of the library now has a real user. `prognostic-optimism` is the
one that exercises `on_degenerate="redraw"`, and it runs on Python 3.9 while the
other two run on 3.13, so the support floor is exercised by an actual consumer
rather than only by the matrix.

`judge-audit`'s `bootstrap_gap` was taken first on purpose: it is the hardest of
the ~27 sites. It resamples DataFrame groups rather than records, recomputes
Cohen's kappa rather than a mean, and carries its own degeneracy handling
because kappa is undefined on a single-label resample. It reproduces exactly,
which is what settled the shape of the general `bootstrap()` API.

`rag-evidence` now imports this package rather than carrying its own copy, and
every number it published still comes out identical through the back-filled
code. Every divergence from the original implementations is listed in
[CHANGELOG.md](CHANGELOG.md), including the one the back-fill itself caught
(`crosses_zero` had to become `crosses_reference` — that project references its
accuracies to chance, so the old name tested 0.5 while claiming to test zero).

## Still to extract

In the order the survey ranks them, by duplication rather than by elegance:

- [x] Clustered bootstrap and the `Interval` verdict
- [x] Append-only spend ledger
- [x] Noise-floor measurement
- [x] Effect-size reporting across a set of conditions (`Interval`, `compare`)
- [x] Number provenance audit
- [x] Self-filling checklist engine
- [x] Calibration: ECE, reliability table, filtering curve, overconfidence interval

Then the part that matters more than any of them: back-filling all three
projects and confirming every published number reproduces to the last digit.
A disagreement there is a bug found, not a number to quietly align.

## Support range

Python 3.9 through 3.13. The floor is not a guess — `prognostic-optimism` runs
on 3.9 while the other two run on 3.13, and both interpreters are installed
locally, so `make test-matrix` verifies both ends before a push, and CI runs
every version in between.

## Naming

A Scottish jury can return three verdicts: guilty, not guilty, and **not
proven** — the last meaning the case was not made, which is not the same as
finding for the defence. That distinction is the one thing this package is
opinionated about, and it turns up in every module:

| | proven against | proven for | not proven |
|---|---|---|---|
| `Interval` | `excludes` | `crosses` | `not estimated` |
| `Checklist` | `flag` | `pass` | `not assessable` |
| `ledger` | — | `measured` / `estimated` | `unrecoverable` |
| `provenance` | untraceable figure | traced | — |

The working name through development was `evalkit`, which is taken on PyPI
anyway. The real reason for waiting was different: a name chosen before the API
stops moving is a name chosen for the wrong thing. It was settled after the last
of the three projects was back-filled and every published number still
reproduced.

## License

MIT.
