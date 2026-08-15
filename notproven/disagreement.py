"""How often two answers to the same question differ, and what that is worth.

Ask a judge the same question twice and it sometimes answers differently. That
rate is the noise floor, and it is the number every other comparison has to be
read against: an experiment that changes something and moves disagreement from
14% to 17% has not found a 17% effect, it has found a 3% one. Reporting the
raw rate as if it were the effect is the single most common way these
measurements are overstated, and it happens because the floor is usually not
measured at all.

The shape recurs. Four sites across ``judge-audit`` computed it, differing only
in how the observations are grouped:

- repeats of one identical prompt, versus the same prompt in the opposite
  presentation order
- repeats under one rubric, versus two rubrics that ask for the same thing in
  different words
- repeats under one rubric, versus two rubrics that ask for opposite things
- annotators who saw the same order, versus annotators who saw opposite orders

In all four, *within* a group is the floor and *between* groups is the floor
plus whatever the manipulation did. Subtract and the difference is the effect,
which is what :func:`notproven.bootstrap_difference` puts an interval around.

**Unparseable answers are dropped, not counted as disagreements.** A reply that
failed to parse is a measurement failure, not a changed opinion, and counting it
as a difference inflates every rate on the page. :class:`Rate` reports how many
were dropped so that a condition losing most of its answers cannot look like a
condition that simply disagreed a lot.

Deliberately absent: a helper that calls something N times to measure its floor.
All four sites here compute the rate from data that already exists, and an API
built for a caller nobody has yet is exactly the kind of generality this package
is trying not to accumulate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Rate:
    """A disagreement rate, with the counts needed to read it."""

    disagree: float
    n_pairs: int
    n_dropped: int = 0

    @property
    def measured(self) -> bool:
        """Whether any pair survived. A rate over no pairs is not zero."""
        return self.n_pairs > 0 and not math.isnan(self.disagree)

    def as_dict(self) -> dict:
        return {
            "disagree": self.disagree,
            "n_pairs": self.n_pairs,
            "n_dropped": self.n_dropped,
        }


def _usable(values: Iterable[Any]) -> Tuple[List[Any], int]:
    """Drop unparseable answers, and say how many there were."""
    kept, dropped = [], 0
    for v in values:
        if v is None:
            dropped += 1
        else:
            kept.append(v)
    return kept, dropped


def pair_rate(pairs: Sequence[Tuple[Any, Any]], n_dropped: int = 0) -> Rate:
    """Share of pairs whose two members differ.

    ``nan`` when there are no pairs, never 0.0. An item that produced one usable
    answer supports no comparison at all, and a zero there would enter a mean as
    perfect agreement.
    """
    pairs = list(pairs)
    if not pairs:
        return Rate(float("nan"), 0, n_dropped)
    n_diff = sum(1 for a, b in pairs if a != b)
    return Rate(n_diff / len(pairs), len(pairs), n_dropped)


def within_rate(groups: Iterable[Sequence[Any]]) -> Rate:
    """The noise floor: disagreement among repeats of identical conditions.

    ``groups`` is one sequence per condition, each holding that condition's
    repeated answers. Pairs are formed *inside* each group and pooled, so two
    repeats of condition A are compared with each other and never with B.

    Pooled across groups rather than averaged over them, because a condition
    that produced five usable answers carries more information about the floor
    than one that produced two.
    """
    pairs: List[Tuple[Any, Any]] = []
    dropped = 0
    for group in groups:
        kept, lost = _usable(group)
        dropped += lost
        pairs += list(combinations(kept, 2))
    return pair_rate(pairs, dropped)


def between_rate(left: Sequence[Any], right: Sequence[Any]) -> Rate:
    """Disagreement across two conditions: the floor plus whatever changed.

    Every answer under ``left`` is compared with every answer under ``right``.
    Read it against :func:`within_rate` on the same item, never on its own.
    """
    a, lost_a = _usable(left)
    b, lost_b = _usable(right)
    return pair_rate(list(product(a, b)), lost_a + lost_b)


def between_rate_across(groups: Mapping[Any, Sequence[Any]],
                        keys: Optional[Sequence[Any]] = None) -> Rate:
    """Disagreement across every pair of the named conditions, pooled.

    For a manipulation expressed as several conditions -- three rewordings that
    ask for the same thing -- rather than as two.
    """
    chosen = [k for k in (keys if keys is not None else groups) if k in groups]
    pairs: List[Tuple[Any, Any]] = []
    dropped = 0
    cleaned = {}
    for key in chosen:
        cleaned[key], lost = _usable(groups[key])
        dropped += lost
    for k1, k2 in combinations(chosen, 2):
        pairs += list(product(cleaned[k1], cleaned[k2]))
    return pair_rate(pairs, dropped)


def excess(over_floor: Rate, floor: Rate) -> float:
    """``over_floor - floor``: what the manipulation moved, above the noise.

    ``nan`` if either side is unmeasured. Subtracting a floor that does not
    exist would return the raw rate, which is the overstatement this module is
    here to prevent -- and it would arrive looking like a measured effect.
    """
    if not (over_floor.measured and floor.measured):
        return float("nan")
    return over_floor.disagree - floor.disagree
