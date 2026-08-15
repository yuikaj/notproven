"""Every published rag-evidence interval, recomputed with notproven.

This is the acceptance test the package is actually judged by. A library
extracted from three call sites is only correct if those call sites still
produce the numbers they published, to the last digit -- and the reports carry
their raw per-question records, so the check reads them directly and costs
nothing: no model calls, no re-run, no cache.

A digit that moves here is a finding, not a nuisance. It means one of the two
implementations is wrong, and which one has to be established and written down
before either is changed. Aligning the new implementation to the old until the
diff goes away would discard exactly the signal this test exists to raise.

Skipped when the sibling repository is not checked out next to this one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from notproven import bootstrap_mean, bootstrap_paired_gap

ROOT = Path(os.environ.get("EVALKIT_SIBLINGS", Path(__file__).resolve().parents[2]))
REPORTS = ROOT / "rag-evidence" / "reports"

#: The published runs all used these. Reproducing them means matching the
#: resampling stream exactly, not merely landing in the same neighbourhood.
N_BOOT, SEED = 2000, 0

pytestmark = pytest.mark.backfill


def load(name: str) -> dict:
    path = REPORTS / name
    if not path.exists():
        pytest.skip(f"rag-evidence reports not found at {REPORTS}")
    return json.loads(path.read_text())


def assert_matches(published: dict, iv, label: str) -> None:
    """Exact equality on the interval, and on the counts under their new names."""
    for field in ("point", "ci_low", "ci_high"):
        assert getattr(iv, field) == published[field], (
            f"{label}.{field}: published {published[field]!r}, "
            f"recomputed {getattr(iv, field)!r}"
        )
    # `n_items` was renamed to `n_units` in the extraction: the old name read as
    # a count of observations when it always counted resampled clusters.
    assert iv.n_units == published["n_items"], label
    assert iv.n_obs == published["n_obs"], label


@pytest.fixture(scope="module")
def anchors():
    return load("01_anchors.json")


@pytest.fixture(scope="module")
def curve():
    return load("02_curve.json")


@pytest.mark.parametrize("report_name", [
    "01_anchors.json", "02_curve.json", "03_paraphrase.json", "04_retrievers.json",
])
def test_published_accuracies_reproduce(report_name):
    report = load(report_name)
    records = report.get("records", {})
    checked = 0
    for condition, summary in report["conditions"].items():
        if condition not in records:
            continue  # a summary carried over from another report's run
        iv = bootstrap_mean(records[condition], "correct", n_boot=N_BOOT, seed=SEED)
        assert_matches(summary["accuracy"], iv, f"{report_name}:{condition}")
        checked += 1
    assert checked, f"no conditions checked in {report_name}"


def test_the_headline_evidence_value_reproduces(anchors):
    """Oracle minus empty: the number the whole project is built around."""
    iv = bootstrap_paired_gap(
        anchors["records"]["oracle"], anchors["records"]["empty"], "correct",
        n_boot=N_BOOT, seed=SEED,
    )
    assert_matches(anchors["evidence_value"], iv, "evidence_value")
    # The published run also recorded the direction as resolved. The three-state
    # verdict has to agree with that boolean, or the extraction changed a claim.
    assert iv.claimable() is anchors["evidence_value_excludes_zero"]


def test_every_curve_gap_reproduces(anchors, curve):
    for key, published in curve["paired_gaps"].items():
        right = (anchors["records"]["oracle"] if key.endswith("_vs_oracle")
                 else anchors["records"]["empty"])
        condition = key.replace("_vs_oracle", "").replace("_vs_empty", "")
        iv = bootstrap_paired_gap(curve["records"][condition], right, "correct",
                                  n_boot=N_BOOT, seed=SEED)
        assert_matches(published, iv, f"curve:{key}")


def test_paraphrase_gaps_reproduce(anchors, curve):
    para = load("03_paraphrase.json")
    for key, published in para["paired_gaps"].items():
        other = key.replace("retrieved_paraphrased_vs_", "")
        right = curve["records"].get(other) or anchors["records"].get(other)
        assert right is not None, f"no records for {other}"
        iv = bootstrap_paired_gap(para["records"]["retrieved_paraphrased"], right,
                                  "correct", n_boot=N_BOOT, seed=SEED)
        assert_matches(published, iv, f"paraphrase:{key}")


def test_dense_minus_bm25_reproduces():
    retr = load("04_retrievers.json")
    iv = bootstrap_paired_gap(
        retr["records"]["retrieved_paraphrased_dense"],
        retr["records"]["retrieved_paraphrased_bm25"],
        "correct", n_boot=N_BOOT, seed=SEED,
    )
    assert_matches(retr["dense_minus_bm25"], iv, "dense_minus_bm25")
    assert iv.claimable() is retr["dense_minus_bm25_excludes_zero"]
