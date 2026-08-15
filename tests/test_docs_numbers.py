"""Every figure in the clustering write-up comes from a simulation result file.

The package ships a check for exactly this defect, so the write-up that argues
for the package is held to it. If the simulation is re-run with different
settings and a number in the prose is not updated, this fails rather than
leaving a document that reads as finished.

Only `docs/why-clustered-bootstrap.md` is audited. README figures are usage
examples -- invented inputs chosen to make an API legible -- and demanding they
trace to a result file would be checking the wrong thing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from notproven import provenance

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "why-clustered-bootstrap.md"
RESULTS = ROOT / "simulations" / "results"

#: Empty on purpose, and checked to stay that way below. The theory column in
#: table C looked like it needed exceptions -- sqrt(1.30), sqrt(1.60) and so on
#: are predictions rather than measurements -- but the simulation writes
#: `predicted_width_ratio` alongside each observed one, so they trace like
#: everything else. Allowlisting them anyway would have parked four traceable
#: figures where a future untraceable one could hide.
ALLOWED: dict = {}


@pytest.mark.backfill
def test_every_figure_in_the_write_up_comes_from_a_simulation():
    results = sorted(RESULTS.glob("*.json"))
    if not results:
        pytest.skip("no simulation results yet; run simulations/clustering.py")

    audit = provenance.audit([DOC], results, allowed=ALLOWED)
    assert audit.ok, audit.summary()
    assert audit.n_figures_checked > 20


@pytest.mark.backfill
def test_the_allowlist_is_still_empty_because_nothing_needs_it():
    """An allowlist entry that is not doing any work is worse than none.

    It reads as "this figure was checked and excused" when the truth is that it
    would have passed anyway -- and it is a place a genuinely untraceable figure
    can arrive later and be waved through.
    """
    assert ALLOWED == {}, (
        "an entry was added; confirm it is actually needed by removing it and "
        "watching the audit fail"
    )
