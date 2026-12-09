"""Evaluation groundwork that three projects each wrote once.

The package exists because ``judge-audit``, ``rag-evidence`` and
``prognostic-optimism`` independently needed the same things -- a bootstrap that
resamples clusters, a rule for what an interval permits you to claim, a spend
record that survives a cached re-run -- and independently wrote them slightly
differently. Thirteen bootstrap implementations across five repositories,
returning the point estimate under six different field names, four of them with
the percentiles hard-coded so the confidence level was not recoverable.

That divergence is the argument for the package and also its main risk: a
library extracted from three call sites can drift into a library for imaginary
ones. Everything here is used by at least one of those projects. Nothing here is
general for its own sake.
"""

from . import calibration, checklist, disagreement, ledger, provenance
from .bootstrap import (
    REDRAW,
    SKIP,
    bootstrap,
    bootstrap_difference,
    bootstrap_independent_gap,
    bootstrap_mean,
    bootstrap_paired_gap,
    pooled_mean,
)
from .interval import (
    CROSSES,
    EXCLUDES,
    NOT_ESTIMATED,
    Interval,
    compare,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "calibration",
    "checklist",
    "disagreement",
    "ledger",
    "provenance",
    "Interval",
    "EXCLUDES",
    "CROSSES",
    "NOT_ESTIMATED",
    "compare",
    "bootstrap",
    "bootstrap_mean",
    "bootstrap_paired_gap",
    "bootstrap_independent_gap",
    "bootstrap_difference",
    "pooled_mean",
    "SKIP",
    "REDRAW",
]
