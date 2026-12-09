"""Does stated confidence track being right?

Accuracy says how often a model is right. Calibration says whether the
confidence it states follows that. The two come apart in the way that matters
downstream: a system that is wrong half the time *and says so* can be routed
around, while one that is wrong half the time at 90% confidence silently
poisons whatever consumes it.

``judge-audit`` (a judge choosing between two answers) and ``rag-evidence`` (a
reader answering yes/no from retrieved passages) each carried a copy of this
module, identical except for docstrings and one column name. It lives here now.

**Units.** Results are always probabilities in [0, 1]. Inputs may be stored
in another unit: both projects ask for an integer percentage on a 50-100 scale
(the answer is binary, so 50 is what "no idea" means), so every function takes
``scale`` -- pass 100 for percentages. ``bins`` and ``thresholds``, when given,
are in the same unit as ``confidence``; left out, the percentage defaults are
converted to it. The division happens where the two
originals did it (after the mean, not before), so results reproduce them to the
last bit rather than to floating-point noise.

**Empty bins contribute nothing.** They are not counted as a perfect zero-gap
bin, which would drag the error down for free on any model that uses a narrow
slice of the scale -- and the models measured so far use a very narrow slice.

numpy only, like the rest of the package. The tabular helpers return lists of
dicts; wrap them in a DataFrame at the call site if you want one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .bootstrap import bootstrap
from .interval import Interval

__all__ = [
    "BINARY_BINS",
    "BINARY_THRESHOLDS",
    "CalibrationSummary",
    "expected_calibration_error",
    "summarize",
    "reliability_table",
    "filtering_curve",
    "bootstrap_overconfidence",
]

#: Bin edges for binary-choice confidence, as percentages (use ``scale=100``).
#: Wider at the bottom because models rarely use the low end, and a bin holding
#: two observations tells you nothing. The last edge sits just above 100 so that
#: a stated 100% lands in the top bin; every bin is half-open, ``[low, high)``.
BINARY_BINS = (50, 70, 80, 90, 95, 100.01)

#: Confidence bars for :func:`filtering_curve`, as percentages.
BINARY_THRESHOLDS = (50, 70, 80, 90, 95)


def _in_unit(edges: Sequence[float], scale: float) -> tuple:
    """Percentage defaults expressed in the caller's unit (``scale``)."""
    if scale == 100:
        return tuple(edges)
    return tuple(e / 100.0 * scale for e in edges)


def _arrays(confidence, correct):
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    if conf.shape != ok.shape:
        raise ValueError(
            f"confidence and correct must pair one to one; got {conf.shape} "
            f"and {ok.shape}"
        )
    return conf, ok


@dataclass(frozen=True)
class CalibrationSummary:
    """Accuracy, mean confidence and the gap between them, over one set."""

    n: int
    accuracy: float
    mean_confidence: float
    overconfidence: float
    ece: float

    def as_dict(self, n_key: str = "n") -> dict:
        """As a dict. ``n_key`` keeps each project's existing column name."""
        return {
            n_key: self.n,
            "accuracy": self.accuracy,
            "mean_confidence": self.mean_confidence,
            "overconfidence": self.overconfidence,
            "ece": self.ece,
        }


def expected_calibration_error(
    confidence: Sequence[float],
    correct: Sequence[float],
    bins: Optional[Sequence[float]] = None,
    scale: float = 1.0,
) -> float:
    """Weighted mean gap between stated confidence and observed accuracy.

    nan on empty input: there is no error to report, and 0.0 would read as a
    perfectly calibrated model.
    """
    conf, ok = _arrays(confidence, correct)
    if conf.size == 0:
        return float("nan")
    if bins is None:
        bins = _in_unit(BINARY_BINS, scale)
    conf = conf / scale
    total = 0.0
    edges = np.asarray(bins, dtype=float) / scale
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(conf[mask].mean() - ok[mask].mean())
    return float(total)


def summarize(
    confidence: Sequence[float],
    correct: Sequence[float],
    bins: Optional[Sequence[float]] = None,
    scale: float = 1.0,
) -> CalibrationSummary:
    """One :class:`CalibrationSummary`; every field nan when there is no data."""
    conf, ok = _arrays(confidence, correct)
    if conf.size == 0:
        nan = float("nan")
        return CalibrationSummary(0, nan, nan, nan, nan)
    acc = float(ok.mean())
    mean_conf = float(conf.mean()) / scale
    return CalibrationSummary(
        n=int(conf.size),
        accuracy=acc,
        mean_confidence=mean_conf,
        overconfidence=mean_conf - acc,
        ece=expected_calibration_error(conf, ok, bins, scale),
    )


def reliability_table(
    confidence: Sequence[float],
    correct: Sequence[float],
    bins: Optional[Sequence[float]] = None,
    scale: float = 1.0,
) -> List[dict]:
    """Per-bin stated confidence against observed accuracy, one dict per bin.

    Empty bins are listed with ``n == 0`` and nan rates rather than dropped, so
    a plot of the table shows where the scale went unused.
    """
    conf, ok = _arrays(confidence, correct)
    if bins is None:
        bins = _in_unit(BINARY_BINS, scale)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi)
        rows.append({
            "bin_low": lo,
            "bin_high": min(hi, 1.0 * scale),
            "n": int(mask.sum()),
            "mean_confidence": float(conf[mask].mean()) / scale if mask.any() else float("nan"),
            "accuracy": float(ok[mask].mean()) if mask.any() else float("nan"),
        })
    return rows


def filtering_curve(
    confidence: Sequence[float],
    correct: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
    scale: float = 1.0,
) -> List[dict]:
    """Accuracy and coverage if only answers at or above a confidence bar are kept.

    The question a practitioner actually has: confidence is only useful if
    discarding the low-confidence answers leaves a more trustworthy set. If
    accuracy barely moves as the bar rises, the number is decoration, however
    well or badly calibrated it looks in aggregate.
    """
    conf, ok = _arrays(confidence, correct)
    if thresholds is None:
        thresholds = _in_unit(BINARY_THRESHOLDS, scale)
    rows = []
    for t in thresholds:
        mask = conf >= t
        rows.append({
            "threshold": t,
            "coverage": float(mask.mean()) if conf.size else float("nan"),
            "n_kept": int(mask.sum()),
            "accuracy": float(ok[mask].mean()) if mask.any() else float("nan"),
        })
    return rows


def bootstrap_overconfidence(
    units: Sequence[dict],
    confidence_key: str = "confidence",
    correct_key: str = "correct",
    scale: float = 1.0,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 95.0,
) -> Interval:
    """Interval for mean stated confidence minus accuracy, resampling units.

    Each unit is one cluster -- a question, an item -- holding two equal-length
    lists under ``confidence_key`` and ``correct_key``, one entry per answer.
    Units whose lists are empty or of different lengths are left out: pairing
    per answer rather than comparing two separately computed means matters when
    parsing fails asymmetrically, since a reply with a verdict but no number
    would otherwise count toward accuracy and not toward confidence, and the gap
    would absorb that mismatch.

    ``scale=100`` for confidences stored as percentages. Not a pooled mean of anything, so it
    goes through :func:`notproven.bootstrap` directly; referenced to zero.
    """
    usable = [
        u for u in units
        if u.get(confidence_key)
        and len(u[confidence_key]) == len(u.get(correct_key, []))
    ]

    def gap(sample: list) -> float:
        conf = np.concatenate([
            np.asarray(u[confidence_key], dtype=float)
            for u in sample
        ])
        ok = np.concatenate([
            np.asarray(u[correct_key], dtype=float) for u in sample
        ])
        if conf.size == 0:
            return float("nan")
        return float(conf.mean() / scale - ok.mean())

    return bootstrap(
        usable, gap, n_boot=n_boot, seed=seed, ci=ci, reference=0.0,
        obs_count=lambda u: len(u[correct_key]),
    )
