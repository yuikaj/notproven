"""The check exists because of one real defect, so that defect is the first
test, and the rest cover the ways such a check silently stops checking.
"""

from __future__ import annotations

import json

from notproven import provenance


def write(tmp_path, name: str, obj) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)
    return str(path)


def test_a_figure_updated_in_one_place_and_not_the_other_is_caught(tmp_path):
    """The defect this was built from.

    counter_only first came back at 0.129 accuracy and +0.735 overconfidence on
    half its questions; the retry brought the full sample in at 0.145 and
    +0.713. The accuracy was updated in the write-up and the overconfidence was
    not, and it read as finished until someone recomputed it by hand.
    """
    report = write(tmp_path, "r.json", {"accuracy": 0.145, "overconfidence": 0.713})
    doc = write(tmp_path, "README.md",
                "accuracy fell to 0.145, overconfidence +0.735\n")

    out = provenance.audit([doc], [report])
    assert not out.ok
    assert [f.value for f in out.unexplained] == [0.735]
    assert "overconfidence" in out.unexplained[0].line


def test_a_clean_write_up_passes(tmp_path):
    report = write(tmp_path, "r.json", {"accuracy": 0.145, "gap": -0.713})
    doc = write(tmp_path, "README.md", "accuracy 0.145, gap -0.713\n")
    assert provenance.audit([doc], [report]).ok


def test_sign_does_not_have_to_match(tmp_path):
    """A drop written as 0.153 and stored as -0.153 is one measurement.
    Requiring the sign would flag the wording rather than the number."""
    report = write(tmp_path, "r.json", {"optimism": -0.153})
    doc = write(tmp_path, "README.md", "selection inflates the c-index by 0.153\n")
    assert provenance.audit([doc], [report]).ok


def test_unicode_minus_is_not_a_different_number(tmp_path):
    report = write(tmp_path, "r.json", {"gap": -0.022})
    doc = write(tmp_path, "README.md", "the gap is −0.022\n")
    assert provenance.audit([doc], [report]).ok


def test_bulk_arrays_are_excluded_and_said_so(tmp_path):
    """With thousands of per-item values in scope, almost any figure matches one
    by chance and the check stops checking. Excluding them silently reads
    exactly like a check that passed."""
    report = write(tmp_path, "r.json", {
        "accuracy": 0.145,
        "per_item": [round(i / 1000, 3) for i in range(900)],
    })
    doc = write(tmp_path, "README.md", "accuracy 0.145 and a stale 0.601\n")

    out = provenance.audit([doc], [report])
    assert [f.value for f in out.unexplained] == [0.601]   # would match per_item
    assert out.excluded_arrays and "per_item" in out.excluded_arrays[0]
    assert "1 bulk array(s) excluded" in out.summary()


def test_a_short_array_is_still_evidence(tmp_path):
    """Only bulk is excluded. A three-element list of results is a result."""
    report = write(tmp_path, "r.json", {"sizes": [0.145, 0.713, 0.601]})
    doc = write(tmp_path, "README.md", "0.145, 0.713 and 0.601\n")
    assert provenance.audit([doc], [report]).ok


def test_allowlisted_figures_pass_and_carry_their_reason(tmp_path):
    report = write(tmp_path, "r.json", {"accuracy": 0.145})
    doc = write(tmp_path, "README.md", "0.145 against a chance floor of 0.500\n")

    assert not provenance.audit([doc], [report]).ok
    out = provenance.audit([doc], [report],
                           allowed={0.500: "chance under balanced labels"})
    assert out.ok


def test_booleans_are_not_read_as_ones(tmp_path):
    report = write(tmp_path, "r.json", {"excludes_zero": True})
    doc = write(tmp_path, "README.md", "the effect is 1.000\n")
    assert not provenance.audit([doc], [report]).ok


def test_multi_digit_figures_are_out_of_scope(tmp_path):
    """Sample sizes, durations and percentages share the d.ddd shape and none of
    them belong in a check against a results file."""
    report = write(tmp_path, "r.json", {"accuracy": 0.145})
    doc = write(tmp_path, "README.md", "took 12.500 seconds over 1200 items\n")
    assert provenance.audit([doc], [report]).ok


def test_the_summary_reports_what_was_examined_not_just_what_failed(tmp_path):
    report = write(tmp_path, "r.json", {"a": 0.145, "b": 0.713})
    doc = write(tmp_path, "README.md", "0.145 and 0.713\n")
    text = provenance.audit([doc], [report]).summary()
    assert "2 figures" in text and "1 document" in text and "every figure traced" in text


def test_explicit_skip_keys_are_reported_as_exclusions_too(tmp_path):
    report = write(tmp_path, "r.json", {"accuracy": 0.145, "records": {"x": 0.601}})
    doc = write(tmp_path, "README.md", "0.145 and 0.601\n")
    out = provenance.audit([doc], [report], skip_keys={"records"})
    assert [f.value for f in out.unexplained] == [0.601]
    assert any("records" in p for p in out.excluded_arrays)
