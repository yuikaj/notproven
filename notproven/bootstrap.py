"""Bootstrap intervals that resample clusters rather than observations.

The reason is always the same shape. Several measurements share a source -- the
same question answered five times, the same patient contributing several
variants, the same annotation unit judged in both presentation orders -- and
they are not independent. Resampling the measurements treats them as separate
evidence and shrinks the interval, reliably enough to turn a null result
significant. Resampling the *clusters* keeps the correlated block together.

Twenty-two call sites across five projects each wrote some version of this
(the README's survey says how that was counted). They diverged on two things
that matter.

**What gets recomputed.** The mean-shaped call sites recompute a mean, so their
implementations inline it. But ``judge-audit`` recomputes Cohen's kappa on every
resample and ``prognostic-optimism`` recomputes a concordance index, and neither
is a mean of anything -- there is no per-observation quantity to average. The
general form is therefore an arbitrary statistic evaluated on a resampled list
of clusters, and the mean is a special case of it, not the other way around.

**What to do when the statistic is undefined.** This is a real disagreement, not
an oversight, and the two projects resolved it in opposite directions:

- ``judge-audit`` lets the nan through, counts how many resamples survived, and
  refuses to read an interval built from too few of them.
- ``prognostic-optimism`` redraws until the resample has at least one event, on
  the grounds that an event-free resample is an artefact of resampling rather
  than a fact about the cohort.

Both are defensible and they answer different questions, so :func:`bootstrap`
takes the choice as an argument instead of picking. What it does not preserve is
``prognostic-optimism``'s unbounded ``while True`` around the redraw: on a cohort
with no events at all that loop cannot terminate, and a bootstrap that hangs is
worse than one that reports it could not estimate. Redraws are capped, and
exhausting the cap counts as a degenerate resample.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Optional, Sequence, Tuple, Type

import numpy as np

from .interval import Interval

#: Let the undefined resample through and count it as unusable.
SKIP = "skip"
#: Draw again, up to ``max_redraws`` times, before giving up on that resample.
REDRAW = "redraw"


def _finite(value) -> Optional[float]:
    """A float, or None if the statistic did not produce a usable number."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def bootstrap(
    units: Sequence,
    statistic: Callable[[list], float],
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 95.0,
    reference: float = 0.0,
    on_degenerate: str = SKIP,
    max_redraws: int = 20,
    obs_count: Optional[Callable] = None,
    degenerate_errors: Tuple[Type[BaseException], ...] = (),
    rng: Optional["np.random.Generator"] = None,
) -> Interval:
    """Percentile interval for ``statistic`` under resampling of ``units``.

    ``units`` is the list of independent clusters -- whatever the thing is that
    can be exchanged without breaking a correlation. One entry per question, per
    patient, per annotation unit. ``statistic`` receives a resampled list of
    those same entries and returns one number.

    The contract for an undefined statistic is to return nan. Callers wrapping a
    library that raises instead (``lifelines`` divides by zero on an event-free
    resample) can name those exception types in ``degenerate_errors``; anything
    not named propagates, because a bug inside the statistic must not be
    silently absorbed into the interval as a lost resample.

    ``obs_count`` maps a unit to how many observations it holds, for reporting
    only. Without it each unit counts as one, which is right when the unit *is*
    the observation.

    ``rng`` accepts an existing generator instead of seeding a fresh one, for
    callers that bootstrap several quantities off one continuing stream. That is
    not the same experiment as seeding each separately -- the intervals are
    drawn from different parts of the stream rather than from the same draws --
    and code doing it deliberately has to be able to keep doing it. ``seed`` is
    ignored when ``rng`` is given.
    """
    if on_degenerate not in (SKIP, REDRAW):
        raise ValueError(f"on_degenerate must be {SKIP!r} or {REDRAW!r}")
    if ci <= 0 or ci >= 100:
        raise ValueError("ci is a percentage strictly between 0 and 100")

    units = list(units)
    n_units = len(units)
    n_obs = (
        sum(int(obs_count(u)) for u in units) if obs_count is not None else n_units
    )

    def evaluate(sample: list) -> Optional[float]:
        try:
            return _finite(statistic(sample))
        except degenerate_errors:
            return None

    if n_units == 0:
        return Interval.unestimated(
            reference=reference, ci_level=ci, n_boot=n_boot,
        )

    point = evaluate(units)
    if point is None:
        # Undefined on the full sample. Resampling cannot rescue that, and
        # spending 2000 draws to discover it wastes the caller's time.
        return Interval.unestimated(
            reference=reference, ci_level=ci,
            n_units=n_units, n_obs=n_obs, n_boot=n_boot,
        )

    if rng is None:
        rng = np.random.default_rng(seed)
    attempts = max_redraws + 1 if on_degenerate == REDRAW else 1
    values = []
    for _ in range(n_boot):
        for _attempt in range(attempts):
            idx = rng.integers(0, n_units, n_units)
            value = evaluate([units[i] for i in idx])
            if value is not None:
                values.append(value)
                break

    if not values:
        # The estimate exists; only the interval failed. Keep it -- a point
        # without bounds is still worth reporting, and `verdict()` already
        # refuses to let it be read as a result.
        return Interval.unestimated(
            reference=reference, ci_level=ci, point=point,
            n_units=n_units, n_obs=n_obs, n_boot=n_boot,
        )

    boots = np.asarray(values, dtype=float)
    tail = (100.0 - ci) / 2.0
    return Interval(
        point=point,
        ci_low=float(np.percentile(boots, tail)),
        ci_high=float(np.percentile(boots, 100.0 - tail)),
        ci_level=ci,
        n_units=n_units,
        n_obs=n_obs,
        n_boot=n_boot,
        n_valid_boot=int(boots.size),
        reference=reference,
    )


# --------------------------------------------------------------------------
# The mean-shaped special cases. Every one of these is `bootstrap` with a
# statistic supplied; they exist because the call sites are common enough that
# writing the closure each time is what produced the duplication.
# --------------------------------------------------------------------------


def _values(unit, key: Optional[str]):
    """The observations a unit holds, whether it is a dict or a bare number."""
    if key is None:
        return [unit]
    if isinstance(unit, dict):
        return unit.get(key) or []
    return getattr(unit, key, None) or []


def pooled_mean(units: Iterable, key: Optional[str] = None) -> float:
    """Mean over every observation, pooled across units.

    Pooled rather than a mean of per-unit means. Units differ in how many
    observations survived -- replies that failed to parse, patients lost to
    follow-up -- and averaging the per-unit means would give a unit with one
    usable observation the same weight as one with five. That is a real choice
    and it is worth stating: pooling weights units by how much they measured.
    """
    vals = [v for u in units for v in _values(u, key)]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_mean(
    units: Sequence,
    key: Optional[str] = None,
    reference: float = 0.0,
    **kw,
) -> Interval:
    """Interval for a pooled per-observation mean, resampling units.

    ``key`` names the field holding each unit's observations, for the common
    case where a unit is a dict like ``{"item_id": ..., "correct": [1, 0, 1]}``.
    Pass ``key=None`` when each unit is itself a single number.

    Set ``reference=0.5`` for an accuracy under balanced labels: the interval
    then reports whether the model beat chance, rather than whether it beat
    zero, which no accuracy ever fails to do.
    """
    usable = [u for u in units if len(_values(u, key)) > 0]
    return bootstrap(
        usable,
        lambda sample: pooled_mean(sample, key),
        reference=reference,
        obs_count=lambda u: len(_values(u, key)),
        **kw,
    )


def bootstrap_paired_gap(
    left: Sequence,
    right: Sequence,
    key: Optional[str] = None,
    unit_id: str = "item_id",
    **kw,
) -> Interval:
    """Interval for ``left - right`` over the units measured on both sides.

    Paired on purpose. Two conditions that share a unit set by construction are
    compared by resampling the pairing once and evaluating both sides on the
    same resample; comparing two independently drawn intervals throws the
    pairing away and widens the comparison with variance that cancels.

    Units missing from either side are dropped rather than compared against
    nothing. A condition can lose a unit entirely -- every reply unparseable,
    every resample degenerate -- and silently pairing what remains against a
    different unit set attributes that attrition to the condition's effect.
    """
    def ident(u):
        return u.get(unit_id) if isinstance(u, dict) else getattr(u, unit_id)

    by_id = {ident(u): u for u in right if len(_values(u, key)) > 0}
    pairs = [
        (l, by_id[ident(l)])
        for l in left
        if len(_values(l, key)) > 0 and ident(l) in by_id
    ]

    return bootstrap(
        pairs,
        lambda sample: (
            pooled_mean([a for a, _ in sample], key)
            - pooled_mean([b for _, b in sample], key)
        ),
        reference=0.0,
        obs_count=lambda pair: len(_values(pair[0], key)),
        **kw,
    )


def bootstrap_independent_gap(
    left: Sequence,
    right: Sequence,
    key: Optional[str] = None,
    reduce: Optional[Callable[[list], float]] = None,
    **kw,
) -> Interval:
    """Interval for ``left - right`` when the two are measured on *different* units.

    The unpaired counterpart of :func:`bootstrap_paired_gap`, and the choice
    between them is a modelling decision rather than a convenience. Pair when
    the two conditions share a unit set by construction -- the same questions
    answered with and without evidence -- because resampling the pairing once
    cancels the variance that unit difficulty contributes to both sides. Do
    *not* pair when the sides are different populations, such as two subject
    domains with their own questions: there is nothing to line up, and pretending
    otherwise would compare arbitrary pairings.

    Each side is resampled independently within a single draw, so the interval
    carries uncertainty from both, which is why it is wider than a paired one on
    comparable data. ``n_units`` reports the two counts summed; neither side
    alone describes the comparison.

    ``reduce`` summarises one side's resample. It defaults to the pooled mean;
    pass ``np.nanmean`` where units can be missing and should be skipped rather
    than propagate.
    """
    left, right = list(left), list(right)
    summarise = reduce if reduce is not None else (lambda u: pooled_mean(u, key))
    n_units = len(left) + len(right)

    if not left or not right:
        return Interval.unestimated(reference=0.0, n_units=n_units, **{
            k: v for k, v in kw.items() if k in ("ci_level", "n_boot")
        })

    n_boot = kw.pop("n_boot", 2000)
    seed = kw.pop("seed", 0)
    ci = kw.pop("ci", 95.0)
    rng = kw.pop("rng", None)
    if kw:
        raise TypeError(f"unexpected arguments: {sorted(kw)}")

    def gap(l_rows: Sequence[int], r_rows: Sequence[int]) -> Optional[float]:
        return _finite(
            summarise([left[i] for i in l_rows]) - summarise([right[i] for i in r_rows])
        )

    point = gap(range(len(left)), range(len(right)))
    if point is None:
        return Interval.unestimated(
            reference=0.0, ci_level=ci, n_units=n_units, n_boot=n_boot,
        )

    if rng is None:
        rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        # Left first, then right, within one draw. The order is part of the
        # stream: swapping it produces a different, equally valid interval.
        l_idx = rng.integers(0, len(left), len(left))
        r_idx = rng.integers(0, len(right), len(right))
        value = gap(l_idx, r_idx)
        if value is not None:
            values.append(value)

    if not values:
        return Interval.unestimated(
            reference=0.0, ci_level=ci, point=point, n_units=n_units, n_boot=n_boot,
        )

    boots = np.asarray(values, dtype=float)
    tail = (100.0 - ci) / 2.0
    return Interval(
        point=point,
        ci_low=float(np.percentile(boots, tail)),
        ci_high=float(np.percentile(boots, 100.0 - tail)),
        ci_level=ci,
        n_units=n_units,
        n_obs=n_units,
        n_boot=n_boot,
        n_valid_boot=int(boots.size),
        reference=0.0,
    )


def bootstrap_difference(
    units: Sequence,
    left_key: str,
    right_key: str,
    **kw,
) -> Interval:
    """Interval for ``left_key - right_key`` measured within the same unit.

    The within-unit sibling of :func:`bootstrap_paired_gap`: use it when both
    quantities already live on one record, as they do for a disagreement rate
    measured against that same item's own noise floor.
    """
    def gap(sample: list) -> float:
        return pooled_mean(sample, left_key) - pooled_mean(sample, right_key)

    usable = [
        u for u in units
        if len(_values(u, left_key)) > 0 and len(_values(u, right_key)) > 0
    ]
    return bootstrap(usable, gap, reference=0.0, **kw)
