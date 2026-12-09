"""A point estimate, its interval, and what you are allowed to claim from it.

Three projects wrote this dataclass three times and none of them agreed on the
field names: across the twenty-two call sites the point estimate arrived under at
least eleven names -- ``point``, ``mean``, ``kappa_gap``, ``excess``, ``share``
and more, listed in the README. Several hard-coded the 2.5 and 97.5
percentiles, so the confidence level was not recoverable from the result at
all. Reconciling that is most of
why this package exists.

The part that is not cosmetic is the verdict.

An interval answers a yes/no question -- does it exclude the reference value --
and the obvious way to expose that is a boolean. That boolean is a trap, because
a bootstrap can fail to produce an interval at all. Cohen's kappa is undefined
when a resample degenerates to a single label; concordance is undefined when a
resample contains no events. Those come back as nan, and ``nan > 0`` is False,
so ``excludes_zero`` reads False for an interval that was never estimated -- the
same answer it gives for a genuine null result, and indistinguishable from it.
The estimate that could not be computed gets reported as "no significant effect".

So the verdict here has three states, not two:

    excludes zero    the interval clears the reference
    crosses zero     it does not
    not estimated    there was not enough usable resampling to say

which is deliberately the same shape as the checklist verdicts in
:mod:`notproven.checklist` -- pass, flag, not assessable. Both refuse to let
missing evidence pass as a negative result. That refusal is the one opinion this
package actually holds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

#: The interval clears the reference value in one direction or the other.
EXCLUDES = "excludes"
#: The interval contains the reference value.
CROSSES = "crosses"
#: No interval. Not a null result -- an absence of one.
NOT_ESTIMATED = "not estimated"

#: Below this share of usable resamples the interval is treated as unestimated.
#: Percentiles over a handful of surviving resamples are not an interval, they
#: are two order statistics of whatever happened to be computable, and the
#: degenerate resamples are rarely missing at random -- they are the draws where
#: the statistic is undefined, which is a property of the data.
MIN_VALID_FRACTION = 0.5


@dataclass(frozen=True)
class Interval:
    """A point estimate with a percentile bootstrap interval.

    ``n_units`` counts the resampled clusters and ``n_obs`` the underlying
    observations. Both are reported because their ratio is what makes a
    clustered interval wider than a naive one, and a reader who sees only
    ``n_obs`` cannot tell that the clustering happened.
    """

    point: float
    ci_low: float
    ci_high: float
    ci_level: float = 95.0
    n_units: int = 0
    n_obs: int = 0
    n_boot: int = 0
    n_valid_boot: int = 0
    #: What the interval is compared against. Zero for a difference, 0.5 for an
    #: accuracy under balanced labels, 1.0 for a ratio.
    reference: float = 0.0

    @classmethod
    def unestimated(
        cls,
        reference: float = 0.0,
        ci_level: float = 95.0,
        n_units: int = 0,
        n_obs: int = 0,
        n_boot: int = 0,
        point: float = float("nan"),
    ) -> "Interval":
        """An interval that could not be computed. Carries the counts anyway.

        The counts are the diagnosis: zero units means nothing was supplied,
        zero valid resamples out of two thousand means the statistic was
        undefined on the data that was.

        ``point`` is kept when the estimate itself exists and only the interval
        failed -- the statistic was computable on the full sample but not on the
        resamples. Discarding it there would be a second loss on top of the
        interval, and the value is still worth reporting as long as it is
        reported without bounds.
        """
        nan = float("nan")
        return cls(
            point=point, ci_low=nan, ci_high=nan, ci_level=ci_level,
            n_units=n_units, n_obs=n_obs, n_boot=n_boot, n_valid_boot=0,
            reference=reference,
        )

    @property
    def estimated(self) -> bool:
        """Whether enough resamples survived to call this an interval."""
        if not all(map(math.isfinite, (self.point, self.ci_low, self.ci_high))):
            return False
        if self.n_boot and self.n_valid_boot < MIN_VALID_FRACTION * self.n_boot:
            return False
        return self.n_units > 0

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    def verdict(self) -> str:
        """One of :data:`EXCLUDES`, :data:`CROSSES`, :data:`NOT_ESTIMATED`.

        This is the safe way to ask the question. Prefer it to
        :attr:`excludes_reference`, which raises rather than answer for an
        interval that does not exist.
        """
        if not self.estimated:
            return NOT_ESTIMATED
        if self.ci_low > self.reference or self.ci_high < self.reference:
            return EXCLUDES
        return CROSSES

    @property
    def excludes_reference(self) -> bool:
        """True when the interval clears the reference.

        Raises :class:`ValueError` when there is no interval, because the
        alternative -- returning False -- is the exact bug this package was
        built around. Call :meth:`verdict` if you need a total function.
        """
        v = self.verdict()
        if v == NOT_ESTIMATED:
            raise ValueError(
                "no interval to test: "
                f"{self.n_valid_boot}/{self.n_boot} resamples usable over "
                f"{self.n_units} units. This is not a null result; the statistic "
                "was undefined on the resampled data. Use verdict() to handle it "
                "explicitly."
            )
        return v == EXCLUDES

    @property
    def crosses_reference(self) -> bool:
        """The complement of :attr:`excludes_reference`. Raises for the same reason.

        Named for the reference rather than for zero. The first back-fill caught
        this: ``rag-evidence`` references its accuracies to chance, so a
        ``crosses_zero`` on that interval would have read "the accuracy might be
        zero" while actually testing 0.5. An accessor whose name contradicts its
        argument is worse than no accessor.
        """
        return not self.excludes_reference

    def claimable(self) -> bool:
        """Whether a directional claim may be made from this interval at all.

        Total, never raises, and False for both a crossing interval and a
        missing one -- appropriate when the question is "may I write this in the
        README", where the two failures have the same answer even though they
        have different diagnoses.
        """
        return self.verdict() == EXCLUDES

    def format(self, digits: int = 3) -> str:
        """``0.141 [0.098, 0.184]``, the one format every report should use."""
        if not self.estimated:
            if math.isfinite(self.point):
                return f"{self.point:.{digits}f} [not estimated]"
            return "not estimated"
        return (
            f"{self.point:.{digits}f} "
            f"[{self.ci_low:.{digits}f}, {self.ci_high:.{digits}f}]"
        )

    def __str__(self) -> str:
        return self.format()

    def as_dict(self) -> dict:
        """Flat dict for a report file.

        ``verdict`` is written out as a string rather than a boolean so that a
        results file distinguishes "crosses" from "not estimated" too. A report
        that stores only ``excludes_zero: false`` has already lost that.
        """
        return {
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "reference": self.reference,
            "n_units": self.n_units,
            "n_obs": self.n_obs,
            "n_boot": self.n_boot,
            "n_valid_boot": self.n_valid_boot,
            "verdict": self.verdict(),
        }


def compare(intervals: dict, digits: int = 3) -> str:
    """Render named intervals as aligned ``name  point [low, high]`` lines.

    Ordering is preserved rather than sorted by point estimate: the caller's
    order is usually the experimental one (baseline first), and re-sorting a
    results table by effect size is how a reader ends up reading the ranking as
    the finding.
    """
    if not intervals:
        return ""
    width = max(len(str(k)) for k in intervals)
    return "\n".join(
        f"{str(name).ljust(width)}  {iv.format(digits)}"
        for name, iv in intervals.items()
    )
