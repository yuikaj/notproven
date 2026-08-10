# evalkit

Evaluation groundwork extracted from three projects that each wrote it once.

`judge-audit`, `rag-evidence` and `prognostic-optimism` were built separately,
for different domains, months apart. Each of them independently needed a
bootstrap that resamples clusters rather than observations, a rule for what an
interval permits you to claim, and a record of spend that survives a cached
re-run. None of them knew about the others. That is the argument for this
package: the need was discovered three times before it was factored out once.

**Status: early.** The bootstrap layer is done, tested, and verified against one
of the three projects' published results. The remaining pieces are listed below.
Treat the interface as unstable until all three are back-filled.

## Does it reproduce?

Every interval `rag-evidence` published — 22 of them, 110 individual values —
recomputed with this package, **exact to the last digit**:

```
compared 110 published values across 22 intervals
every published value reproduces exactly
```

The reports carry their raw per-question records, so the check reads them
directly: no model calls, no re-run, no cache. It runs as part of the suite
(`pytest -m backfill`) and skips when the sibling repository is not checked out.

This is the acceptance test the package is judged by, and the rule around it
matters more than the result: a digit that moves is a **finding**. It means one
of the two implementations is wrong, and which one has to be established and
written down before either changes. Aligning the new code to the old until the
diff disappears would discard the one signal this test exists to raise.

## What the survey found

Grepping the five repositories for existing implementations, before writing any
new code:

| Piece | Written | Where |
|---|---|---|
| Clustered bootstrap | **13 times** across 5 repos | `judge-audit` (7), `rag-evidence` (3), `prognostic-optimism` (1), `scrna-agent` (1), `movielens-ranker` (1) |
| Spend ledger | 3 times | `rag-evidence` (append-only), `judge-audit` (overwritable, and it lost its running total to exactly that), `scrna-agent` |
| Noise-floor measurement | 3 times, three shapes | `judge-audit` ×2, `rag-evidence` |
| Number provenance audit | once | `rag-evidence` |
| Self-filling checklist | once | `prognostic-optimism` |

The thirteen bootstraps returned the point estimate under six different field
names — `point`, `mean`, `kappa_gap`, `excess`, `overconfidence`, `share`. Four
of them hard-coded the 2.5 and 97.5 percentiles, so the confidence level was not
recoverable from the result. Five reported whether the interval excluded zero
and eight did not.

That inconsistency is not a tidiness complaint. It is the reason the `Interval`
type below carries a verdict instead of leaving each caller to re-derive one.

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

This is deliberately the same shape as the checklist verdicts still to be
extracted from `prognostic-optimism` — pass, flag, **not assessable**. Both
refuse to let missing evidence pass as a negative result.

## Usage

```python
from evalkit import bootstrap, bootstrap_mean, bootstrap_paired_gap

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

## Back-fill status

| Project | Status | Published values reproduced |
|---|---|---|
| `rag-evidence` | done | **197 / 197, exact** |
| `judge-audit` | not started | — |
| `prognostic-optimism` | not started | — |

`rag-evidence` now imports this package rather than carrying its own copy, and
every number it published still comes out identical through the back-filled
code. Every divergence from the original implementations is listed in
[CHANGELOG.md](CHANGELOG.md), including the one the back-fill itself caught
(`crosses_zero` had to become `crosses_reference` — that project references its
accuracies to chance, so the old name tested 0.5 while claiming to test zero).

## Still to extract

In the order the survey ranks them, by duplication rather than by elegance:

- [x] Clustered bootstrap and the `Interval` verdict
- [ ] Append-only spend ledger
- [ ] Noise-floor measurement
- [ ] Effect-size reporting across a set of conditions
- [ ] Number provenance audit
- [ ] Self-filling checklist engine

Then the part that matters more than any of them: back-filling all three
projects and confirming every published number reproduces to the last digit.
A disagreement there is a bug found, not a number to quietly align.

## Support range

Python 3.9 through 3.13. The floor is not a guess — `prognostic-optimism` runs
on 3.9 while the other two run on 3.13, and both interpreters are installed
locally, so `make test-matrix` verifies both ends rather than trusting CI to
discover it later.

## Naming

`evalkit` is taken on PyPI. The distribution name is deliberately unsettled
until the back-fill is done, because a name chosen before the API stops moving
is a name chosen for the wrong thing.

## License

MIT.
