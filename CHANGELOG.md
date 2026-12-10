# Changelog

## 0.1.0 (prepared, not yet published)

First extraction. The distribution name is settled as `notproven` (free on PyPI
and TestPyPI as of 2026-12-09); nothing has been uploaded yet.

### Release preparation

No runtime behaviour changed. Everything below is packaging, typing, tests or
documentation.

- Ships `py.typed`. mypy passes over the package, and CI runs it, so the marker
  is a promise that is checked. Making it pass meant five annotation fixes:
  `degenerate_errors` is now typed `Tuple[Type[BaseException], ...]` (it was
  `Tuple[type, ...]`, which admitted non-exceptions the `except` clause would
  reject at runtime anyway); two internal helpers and two locals in `ledger`
  were annotated to match what they already received.
- `docs/api.md`, generated from signatures and docstrings by
  `scripts/api_docs.py`. A test fails when the code changes and the reference
  was not regenerated.
- CI (GitHub Actions): the suite on Python 3.9 through 3.13, then mypy, a build
  and `twine check --strict`. The back-fill tests skip there, as they need the
  sibling projects checked out.
- Edge-case tests found by coverage (`tests/test_edges.py`): non-finite values,
  units as objects, a misspelt keyword, empty inputs, blank ledger lines. Line
  coverage is 99%; the two lines left need a resample that is degenerate on
  every draw.
- Packaging: SPDX `license = "MIT"` with `license-files`, replacing the
  table form and the licence classifier that setuptools deprecates; build
  requirement raised to `setuptools>=77` accordingly. `Typing :: Typed` and
  `Development Status :: 3 - Alpha` classifiers. The `dev` extra adds
  `pytest-cov`, `mypy`, `build` and `twine`.
- `make coverage`, `make typecheck`, `make docs`, `make dist`. `make dist` builds
  and checks; uploading stays a separate, deliberate step.

### Added

- `calibration` — expected calibration error, a summary (accuracy, mean
  confidence, overconfidence, ECE), a reliability table, a confidence-filtering
  curve, and `bootstrap_overconfidence()` returning an `Interval`. Extracted
  from `judge-audit` and `rag-evidence`, which carried identical copies; both
  now wrap it and their output is unchanged bit for bit. Results are always
  probabilities; inputs stored as percentages pass `scale=100`, and default
  bins/thresholds follow `scale`. numpy only: the tables are lists of dicts.
  Additive — no existing name changed, so `scrna-agent`'s imports are
  unaffected.
- `bootstrap()` — percentile interval for an arbitrary statistic under
  resampling of clusters. The general form: `bootstrap_mean`,
  `bootstrap_paired_gap` and `bootstrap_difference` are closures over it.
- `Interval` — point estimate, bounds, confidence level, cluster and
  observation counts, and a three-state `verdict()`.
- `compare()` — aligned rendering of named intervals.
- `ledger` — append-only spend record with three states: measured, `estimated`
  (reconstructed, note required), and `unrecoverable` (the run cost something
  and the amount is gone). `total()` reports them separately and flags a total
  containing unrecoverable runs as a lower bound. Also `by_experiment()`,
  `read()` and `format_total()`.
- `provenance.audit()` — checks that every figure in a write-up appears in a
  result file. Bulk per-item arrays are excluded by size rather than by a
  hand-maintained key list, and `Audit` reports which ones it excluded: a check
  that quietly narrows what it examines reads exactly like one that passed.
- `checklist` — items that compute their own verdict from supplied evidence.
  Three verdicts, and an item whose evidence is missing is never a pass. An item
  requiring a field the evidence does not define raises instead, because a typo
  in a field name would otherwise be indistinguishable from an honest gap.
- `disagreement` — noise-floor and cross-condition rates. Unparseable answers
  are dropped and counted rather than scored as disagreements; a rate over zero
  pairs is `nan` rather than `0.0`; and `excess()` refuses to subtract a floor
  that was never measured, since returning the raw rate there is the
  overstatement the module exists to prevent.

### Behaviour that differs from the source implementations

Each of these is a deliberate divergence from at least one of the three
projects. They are listed because a library extracted from working code has to
say where it stopped agreeing with it.

**The verdict is three-state, and the boolean accessor raises.**
Several of the source call sites exposed `excludes_zero` as a plain boolean. A
bootstrap can fail to produce an interval at all — kappa is undefined
on a single-label resample, concordance on an event-free one — and those arrive
as `nan`. Since `nan > 0` is `False`, the boolean reports an estimate that was
never computed as "no significant effect", which is also what it reports for a
genuine null. `verdict()` returns `excludes` / `crosses` / `not estimated`, and
`excludes_reference` raises rather than answer for the third. `claimable()` is
the total function for call sites that must serialise something.

**Degenerate resamples: `judge-audit` skips, `prognostic-optimism` redraws, and
neither is the default.** Both are defensible and they answer different
questions, so `on_degenerate` takes the choice as an argument.

**`prognostic-optimism`'s unbounded redraw loop is not carried over.**
`prognostic/protocols.py:191` wraps its redraw in `while True`, waiting for a
resample containing at least one event. On a cohort with no events that loop
cannot terminate. Redraws are capped at `max_redraws` and exhausting the cap
counts the resample as degenerate. A bootstrap that reports it could not
estimate is strictly better than one that hangs.

**An exception raised inside the statistic is no longer absorbed.**
Callers wrapping a library that raises instead of returning `nan` (`lifelines`
divides by zero on an event-free resample) name those types in
`degenerate_errors`. Anything unnamed propagates. The alternative — catching
broadly — turns a typo in a column name into a slightly narrower interval.

**A statistic undefined on the full sample short-circuits.**
No source implementation checked this; they spent all 2000 resamples before
returning `nan`.

**`n_items` renamed to `n_units`.**
The field always counted resampled clusters and never observations, and in
`rag-evidence`'s reports the two differ by the replicate factor: 100 versus 300.
Published reports are not rewritten — `rag-evidence`'s `02_curve.py` reads both
spellings, because it merges fresh summaries with anchor summaries loaded from a
report written before the rename.

**The reference value is carried on the interval.**
`rag-evidence` had a separate `contains_chance` property hard-wired to 0.5, and
`judge-audit`'s rubric module had `above_half`. Both are `reference=` now, so
one verdict rule serves an accuracy against chance, a difference against zero
and a ratio against one.

### Found while back-filling

**`crosses_zero` → `crosses_reference`.**
Caught on the first back-fill, before release. `rag-evidence` references its
accuracies to chance, so `crosses_zero` on one of those intervals would have
read "the accuracy might be zero" while actually testing 0.5. An accessor whose
name contradicts its argument is worse than not having it.

**`notproven` is not declared in `rag-evidence`'s `pyproject.toml`.**
The name on PyPI belongs to an unrelated project, so declaring the dependency
would make a clean `pip install` pull down a stranger's package and fail later
with a confusing import error. It is installed from the sibling checkout via the
Makefile until the distribution name is settled. This is a concrete cost of
leaving the name open, and it is the right trade for now — a name pinned before
the API stops moving is pinned to the wrong thing.

**A point estimate survives when only the interval fails.**
Found while back-filling `judge-audit`. A statistic can be computable on the
full sample and undefined on every resample; the first implementation threw the
point estimate away along with the bounds. It is kept now, and `format()` prints
`0.420 [not estimated]`. `verdict()` still refuses to let it read as a result.

**`bootstrap(rng=...)` accepts an existing generator.**
Found back-filling `judge-audit`'s rubric module, which bootstraps five
per-rubric shares off a single generator defined outside the closure: each share
is drawn from where the previous one stopped. Seeding a fresh generator per call
is a different experiment -- the five intervals come from the same draws rather
than from successive ones -- and would have moved all five published numbers at
once. `seed` is ignored when `rng` is given.

**The redraw cap is confirmed inert on the data it was written for.**
`prognostic-optimism`'s external validation draws 12000 bootstrap samples across
six models and two cohorts, and not one of them exhausted its redraws: every
`n_boot` came back at the full 1000. So capping the loop changed nothing about
the published numbers and only removed the case where it cannot terminate. The
back-fill test asserts the count rather than assuming it, because a cohort
event-poor enough to run out of redraws would silently build its interval from
fewer draws than the report claims.

Getting there needed one care point. The original redraws on
`event[idx].sum() == 0`, checked *before* computing concordance, while
`notproven` redraws when the statistic comes back undefined. The supplied
statistic therefore tests that same condition itself and returns `nan`, so the
redraw fires on identical draws; leaving it to `lifelines` to raise would have
been a different condition and a different resampling stream.

**The ledger needed a third state, and `rag-evidence`'s `estimated` flag was
not enough on its own.**
Merging reconstructions into the headline total reports a figure nobody
observed: `rag-evidence`'s own ledger is $13.17 of which $6.20, 47%, is
reconstruction, and the old `total()` returned the one number. Estimates are
summed separately now, and an estimate without a note explaining the
reconstruction is refused.

`judge-audit` then needed a state neither project had. Three of its runs -- 2150
judgments -- had their prices overwritten by cached re-runs, and unlike
`rag-evidence` there is no same-experiment rate left to rebuild from: the two
surviving Haiku rates differ by 45% ($0.0057 and $0.0040 per call), so any
figure derived from them would be indefensible. Recording `0.0` would lower the
total with a false number; omitting the runs would hide that the total is
incomplete. `unrecoverable=True` records that the run happened, keeps its call
counts, carries no price, and makes the total report itself as a lower bound.

**`bootstrap_independent_gap` — the unpaired counterpart.**
The last site needed a shape the library did not have. `judge-audit`'s domain
gap compares two subject domains with their own questions, so there is nothing
to pair: each side has to be resampled independently within a single draw.
`bootstrap_paired_gap` would be wrong there, and two separately-drawn intervals
would be wrong differently. Having both named makes the choice between them
something someone has to make rather than something that gets defaulted.

**The survey undercounted itself, then overcounted itself.**
The first pass grepped for function definitions and found thirteen —
undercounting by half, because `position.py` and `selfpref.py` name their
bootstraps after what they measure rather than after the method.

Recounting by `np.percentile` calls gave about twenty-seven, which overcounted.
Five of `prognostic-optimism`'s apparent six take percentiles of twenty-five
genuinely repeated train/test splits: an empirical distribution measured
directly, not a resampling approximation of one. Replacing those with a
bootstrap would have changed what the number means, so they were left alone.

The honest count is sites that resample: twenty-two, twenty of them in the three
projects that were back-filled. Corrected in the README.

### Back-fill status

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

`judge-audit`'s `bootstrap_gap` was taken first because it is the hardest site
of the twenty-seven: it resamples DataFrame groups rather than records,
recomputes Cohen's kappa rather than a mean, and carries its own degeneracy
handling. It reproduces exactly, including `n_valid_boot` and the degeneracy
flag, which is what settled the shape of the general `bootstrap()` API.

`rag-evidence`'s figure covers every accuracy, overconfidence interval, paired
gap and derived boolean in `reports/0[1-4]_*.json`, recomputed through the
back-filled code from the raw per-question records. No model calls, no re-run.

The rule these numbers enforce: a digit that moves is a finding. One of the two
implementations would be wrong, and which one has to be established and written
down before either changes. Aligning the new code to the old until the diff
disappears discards the only signal this check exists to raise.
