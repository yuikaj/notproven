"""An append-only record of what was actually spent.

The failure this prevents leaves no trace. Each report file stores the cost of
the run that wrote it, and that number is correct exactly once. Re-run the
experiment and every answer is served from cache, so the run costs nothing, the
field is overwritten with ``0.0``, and the real spend is gone -- unrecoverably,
because the individual answers were never priced separately. Nothing errors.
Nothing looks wrong. The results file simply says the experiment was free.

This is not hypothetical. ``judge-audit`` lost its running total to exactly this
and had to reconstruct it from terminal scrollback; ``rag-evidence`` then hit it
twice more before the ledger existed, and two entries in its ``spend.jsonl``
are still marked as reconstructions rather than measurements. One of them
carries the note "This entry is why the ledger exists."

So spend is appended here instead, one line per run, and never rewritten. A
cached re-run appends a zero, which is honest: that run really did cost nothing.

**Estimates are tracked apart from measurements.** Reconstructed figures are
real information and belong in the ledger, but a total that silently adds them
to measured spend reports a number nobody measured. In the ledger this was
extracted from, six entries totalling $13.17 include $6.20 of reconstruction --
47% of the headline figure, invisible in the return value. :func:`total`
separates the two.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Union

PathLike = Union[str, Path]


def record(
    path: PathLike,
    experiment: str,
    model: str,
    cost_usd: Optional[float],
    n_calls: int,
    n_cached: int,
    estimated: bool = False,
    unrecoverable: bool = False,
    note: str = "",
    **extra,
) -> dict:
    """Append one run's spend and return the entry written.

    Three kinds of entry, because a spend record has three honest states and
    collapsing them loses the distinction that matters:

    *measured*
        The default. Someone observed this number.
    *estimated*
        ``estimated=True`` with a note saying how it was reconstructed. Real
        information, but not a measurement, and a total that adds it in
        silently reports a figure nobody observed.
    *unrecoverable*
        ``unrecoverable=True`` and ``cost_usd=None``. The run happened and cost
        something; the amount is gone. Recording it as ``0.0`` would be a lie
        that lowers the total, and omitting the run entirely would hide that
        the total is incomplete. This state exists because ``judge-audit`` has
        three such runs -- 2150 calls whose price was overwritten by cached
        re-runs, with no same-experiment rate left to reconstruct from.

    ``estimated`` and ``unrecoverable`` are named arguments rather than
    free-form extras because each changes how every downstream figure must be
    read.

    ``n_fresh`` is derived here rather than taken from the caller, so it cannot
    disagree with the two counts it comes from.
    """
    if estimated and unrecoverable:
        raise ValueError(
            "an entry is either reconstructed or unrecoverable, not both: "
            "if it can be reconstructed, record the reconstruction"
        )
    if estimated and not note:
        raise ValueError(
            "an estimated entry needs a note saying how it was reconstructed; "
            "a figure nobody can retrace is not evidence"
        )
    if unrecoverable and not note:
        raise ValueError(
            "an unrecoverable entry needs a note saying what was lost and how"
        )
    if unrecoverable and cost_usd not in (None, 0, 0.0):
        raise ValueError(
            "an unrecoverable entry carries no cost figure; pass cost_usd=None"
        )
    if not unrecoverable and cost_usd is None:
        raise ValueError("cost_usd is required unless unrecoverable=True")

    entry = {
        "experiment": experiment,
        "model": model,
        "cost_usd": None if unrecoverable or cost_usd is None else round(float(cost_usd), 4),
        "n_calls": int(n_calls),
        "n_cached": int(n_cached),
        "n_fresh": int(n_calls) - int(n_cached),
    }
    if estimated:
        entry["estimated"] = True
    if unrecoverable:
        entry["unrecoverable"] = True
    entry.update(extra)
    if note:
        entry["note"] = note

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def read(path: PathLike) -> List[dict]:
    """Every readable entry, oldest first. Missing ledger reads as empty.

    Unparseable lines are skipped rather than raised on. An append-only file
    written by a process that can be interrupted will eventually have a torn
    last line, and refusing to read the whole history because of it would make
    the ledger useless exactly when something has gone wrong. Use
    :func:`unreadable_lines` to find out whether any were dropped.
    """
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def unreadable_lines(path: PathLike) -> int:
    """How many non-empty lines could not be parsed. Should be 0 or 1."""
    path = Path(path)
    if not path.exists():
        return 0
    bad = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError:
            bad += 1
    return bad


def total(path: PathLike, experiment: Optional[str] = None) -> dict:
    """Sum every recorded run, keeping estimates separate from measurements.

    ``cost_usd`` is the headline figure and includes measurements and estimates,
    because that is what was spent as far as anyone can tell. ``measured_usd``
    is the part that was actually observed. When they differ, the difference is
    the part of the headline that no receipt supports, and a report quoting the
    headline without it is quoting a reconstruction as a measurement.

    When ``n_unrecoverable_runs`` is non-zero the headline is a **lower bound**:
    those runs cost something that no longer exists anywhere.
    ``unrecoverable_calls`` says how much work is unpriced, which is the only
    handle left on how large the gap might be.

    Pass ``experiment`` to total one experiment rather than the whole ledger.
    """
    rows = read(path)
    if experiment is not None:
        rows = [r for r in rows if r.get("experiment") == experiment]

    def cost(r) -> float:
        value = r.get("cost_usd")
        return 0.0 if value is None else float(value)

    lost = [r for r in rows if r.get("unrecoverable")]
    priced = [r for r in rows if not r.get("unrecoverable")]
    measured = sum(cost(r) for r in priced if not r.get("estimated"))
    estimated = sum(cost(r) for r in priced if r.get("estimated"))

    return {
        "cost_usd": round(measured + estimated, 4),
        "measured_usd": round(measured, 4),
        "estimated_usd": round(estimated, 4),
        "n_runs": len(rows),
        "n_estimated_runs": sum(1 for r in priced if r.get("estimated")),
        "n_unrecoverable_runs": len(lost),
        "unrecoverable_calls": sum(int(r.get("n_calls", 0)) for r in lost),
        "is_lower_bound": bool(lost),
        "n_fresh": sum(int(r.get("n_fresh", 0)) for r in rows),
        "unreadable_lines": unreadable_lines(path),
    }


def by_experiment(path: PathLike) -> dict:
    """Totals per experiment, in the order each first appears in the ledger.

    The question the per-run entries cannot answer on their own. It is also the
    question a re-run destroys in a report file: after a cached re-run the
    report says the experiment was free, and only the accumulated ledger still
    knows what it cost.
    """
    rows = read(path)
    names: List[Optional[str]] = []
    for r in rows:
        name = r.get("experiment")
        if name not in names:
            names.append(name)
    return {name: total(path, experiment=name) for name in names}


def format_total(path: PathLike) -> str:
    """One line for a script's closing output.

    Says so explicitly when part of the figure is reconstructed, because the
    place this gets read is a terminal, once, by someone who will not open the
    ledger to check.
    """
    t = total(path)
    verb = "at least" if t["is_lower_bound"] else ""
    line = f"${t['cost_usd']:.2f} recorded across {t['n_runs']} runs"
    if verb:
        line = f"{verb} {line}"
    if t["n_estimated_runs"]:
        line += (
            f" (${t['measured_usd']:.2f} measured, "
            f"${t['estimated_usd']:.2f} reconstructed across "
            f"{t['n_estimated_runs']} of them)"
        )
    if t["n_unrecoverable_runs"]:
        line += (
            f"; {t['n_unrecoverable_runs']} run(s) totalling "
            f"{t['unrecoverable_calls']} calls have no recoverable price"
        )
    if t["unreadable_lines"]:
        line += f"; {t['unreadable_lines']} unreadable line(s) skipped"
    return line
