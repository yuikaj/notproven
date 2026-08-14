"""Every figure in a write-up must exist in a result file.

Write-up tables are typed by hand from the reports. That is fine until a result
changes: an experiment is re-run, one number is updated, and a second number
derived from it is not. Nothing errors. The stale figure is the right shape,
sits in the right column, and is wrong.

This caught exactly that once. ``rag-evidence``'s ``counter_only`` condition
first came back on half its questions at 0.129 accuracy and +0.735
overconfidence; the retry brought the full sample in at 0.145 and +0.713. The
accuracy was updated in the write-up and the overconfidence was not, and it read
as finished for as long as nobody recomputed it by hand.

So every figure in the documents is checked against the union of every number in
the reports. Figures that legitimately come from elsewhere go on an allowlist
with a reason attached -- which is the point of the allowlist rather than a
concession to it: an unexplained number in a results document is a defect, and
the allowlist is where the explanations live instead of in someone's memory.

**On bulk arrays.** Reports often carry per-item arrays holding thousands of
values. Include them and almost any figure matches one by chance, so the check
silently stops checking. The original handled this with a hand-maintained list
of keys to skip. Here the arrays are found by size instead, and -- more
importantly -- :class:`Audit` reports which ones it excluded. A check that
quietly narrows what it examines reads exactly like a check that passed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Union

PathLike = Union[str, Path]

#: Matches ``d.ddd`` -- a single leading digit, three decimals -- which is the
#: shape of the quantities these projects report: accuracies, kappas, effect
#: sizes, c-indexes. Deliberately not ``\d+\.\d{3}``: sample sizes, durations
#: and percentages share that shape and none of them belong in a provenance
#: check against a results file.
DEFAULT_PATTERN = re.compile(r"(?<![\w.])-?\d\.\d{3}(?![\d])")

#: Arrays at least this long are treated as per-item bulk and excluded.
DEFAULT_BULK_SIZE = 50


@dataclass(frozen=True)
class Finding:
    """A figure in a document that no report and no allowlist explains."""

    document: str
    value: float
    line: str

    def __str__(self) -> str:
        return f"{self.document}: {self.value:.3f} <- {self.line}"


@dataclass
class Audit:
    """The result. Carries what was skipped as prominently as what failed."""

    unexplained: List[Finding] = field(default_factory=list)
    n_documents: int = 0
    n_reports: int = 0
    n_figures_checked: int = 0
    n_values_available: int = 0
    #: JSON paths of arrays excluded for being per-item bulk. Reported because
    #: excluding the wrong one turns this into a check that examines nothing.
    excluded_arrays: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unexplained

    def summary(self) -> str:
        head = (
            f"{self.n_figures_checked} figures across {self.n_documents} "
            f"document(s), against {self.n_values_available} values from "
            f"{self.n_reports} report(s)"
        )
        if self.excluded_arrays:
            head += f"; {len(self.excluded_arrays)} bulk array(s) excluded"
        if self.ok:
            return f"{head} -- every figure traced"
        lines = "\n  ".join(str(f) for f in self.unexplained)
        return f"{head}\n\n{len(self.unexplained)} untraceable:\n  {lines}"


def _walk(node, path: str, out: Set[float], excluded: List[str],
          bulk_size: int, digits: int, skip_keys: Set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in skip_keys:
                excluded.append(f"{path}/{key}")
                continue
            _walk(value, f"{path}/{key}", out, excluded, bulk_size, digits, skip_keys)
    elif isinstance(node, list):
        if len(node) >= bulk_size:
            excluded.append(f"{path}[{len(node)}]")
            return
        for i, value in enumerate(node):
            _walk(value, f"{path}[{i}]", out, excluded, bulk_size, digits, skip_keys)
    elif isinstance(node, bool):
        return  # True is not 1.0 here
    elif isinstance(node, (int, float)):
        out.add(round(abs(float(node)), digits))


def values_in_reports(
    reports: Iterable[PathLike],
    bulk_size: int = DEFAULT_BULK_SIZE,
    digits: int = 3,
    skip_keys: Optional[Set[str]] = None,
):
    """Every summary-level number in the reports, rounded, plus what was skipped.

    Returns ``(values, excluded_paths)``. Values are absolute: a document
    reporting a drop as ``0.153`` and a report storing ``-0.153`` are the same
    measurement, and requiring the sign to match would flag the wording rather
    than the number.
    """
    values: Set[float] = set()
    excluded: List[str] = []
    for path in reports:
        path = Path(path)
        data = json.loads(path.read_text())
        _walk(data, path.name, values, excluded, bulk_size, digits, skip_keys or set())
    return values, excluded


def audit(
    documents: Sequence[PathLike],
    reports: Sequence[PathLike],
    allowed: Optional[Dict[float, str]] = None,
    bulk_size: int = DEFAULT_BULK_SIZE,
    digits: int = 3,
    pattern: re.Pattern = DEFAULT_PATTERN,
    skip_keys: Optional[Set[str]] = None,
) -> Audit:
    """Check that every figure in ``documents`` appears in ``reports``.

    ``allowed`` maps a figure to the reason it is not a result of this project
    -- a constant of the design, a number cited from elsewhere. The reason is
    required by the shape of the argument because an allowlist without reasons
    becomes the place failures go to be forgotten.
    """
    allowed = allowed or {}
    measured, excluded = values_in_reports(reports, bulk_size, digits, skip_keys)

    result = Audit(
        n_documents=len(documents),
        n_reports=len(reports),
        n_values_available=len(measured),
        excluded_arrays=excluded,
    )

    for doc in documents:
        doc = Path(doc)
        text = doc.read_text().replace("−", "-")  # unicode minus
        for match in pattern.findall(text):
            value = round(abs(float(match)), digits)
            result.n_figures_checked += 1
            if value in measured or value in allowed:
                continue
            line = next(
                (l.strip() for l in text.splitlines() if match.lstrip("-") in l), ""
            )
            result.unexplained.append(Finding(doc.name, value, line[:120]))

    return result
