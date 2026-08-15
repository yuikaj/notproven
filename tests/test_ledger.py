"""The ledger exists because of one failure mode, so that failure gets the
first test, and the rest cover the ways a total can mislead.
"""

from __future__ import annotations

import json

import pytest

from notproven import ledger


def test_a_cached_rerun_appends_instead_of_overwriting(tmp_path):
    """The failure this exists to prevent leaves no trace.

    A re-run serves every answer from cache, costs nothing, and rewrites the
    report's cost field with 0.0. The real spend is then unrecoverable, because
    individual answers were never priced. Appending keeps the first figure.
    """
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "curve", "m", 4.60, n_calls=1200, n_cached=0)
    ledger.record(path, "curve", "m", 0.00, n_calls=1200, n_cached=1200)
    t = ledger.total(path)
    assert t["cost_usd"] == 4.6
    assert t["n_runs"] == 2
    assert t["n_fresh"] == 1200


def test_fresh_call_count_is_derived_not_trusted(tmp_path):
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "anchors", "m", 2.31, n_calls=600, n_cached=6)
    assert json.loads(path.read_text())["n_fresh"] == 594


def test_missing_ledger_reads_as_nothing_spent(tmp_path):
    assert ledger.total(tmp_path / "absent.jsonl")["cost_usd"] == 0.0
    assert ledger.read(tmp_path / "absent.jsonl") == []


def test_estimates_are_not_added_silently_to_measurements(tmp_path):
    """A total that merges them reports a figure nobody measured.

    The ledger this was extracted from has $6.20 of reconstruction inside a
    $13.17 headline -- 47% of it, invisible in the return value.
    """
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "anchors", "m", 2.31, n_calls=600, n_cached=6)
    ledger.record(path, "curve", "m", 4.60, n_calls=1294, n_cached=0,
                  estimated=True, note="reconstructed from the observed rate")

    t = ledger.total(path)
    assert t["cost_usd"] == 6.91          # what was spent, as far as anyone knows
    assert t["measured_usd"] == 2.31      # what anyone can show a receipt for
    assert t["estimated_usd"] == 4.60
    assert t["n_estimated_runs"] == 1


def test_an_estimate_without_a_reconstruction_note_is_refused(tmp_path):
    """A figure nobody can retrace is not evidence."""
    with pytest.raises(ValueError, match="how it was reconstructed"):
        ledger.record(tmp_path / "s.jsonl", "curve", "m", 4.6,
                      n_calls=1, n_cached=0, estimated=True)


def test_the_headline_line_says_when_part_of_it_is_reconstructed(tmp_path):
    """It gets read in a terminal, once, by someone who will not open the file."""
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "a", "m", 2.31, n_calls=600, n_cached=6)
    assert "reconstructed" not in ledger.format_total(path)

    ledger.record(path, "b", "m", 4.60, n_calls=1, n_cached=0,
                  estimated=True, note="from the observed per-call rate")
    line = ledger.format_total(path)
    assert "$6.91" in line and "$2.31 measured" in line and "reconstructed" in line


def test_a_torn_last_line_does_not_hide_the_whole_history(tmp_path):
    """An append-only file written by an interruptible process eventually has
    one. Refusing to read the history because of it makes the ledger useless
    exactly when something has gone wrong."""
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "a", "m", 1.0, n_calls=10, n_cached=0)
    with path.open("a") as fh:
        fh.write('{"experiment": "b", "cost_us')  # killed mid-write

    t = ledger.total(path)
    assert t["cost_usd"] == 1.0
    assert t["n_runs"] == 1
    # Skipped, but not silently.
    assert t["unreadable_lines"] == 1
    assert "unreadable" in ledger.format_total(path)


def test_per_experiment_totals_survive_a_rerun_that_a_report_would_not(tmp_path):
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "anchors", "m", 2.31, n_calls=600, n_cached=6)
    ledger.record(path, "curve", "m", 4.60, n_calls=1294, n_cached=0)
    ledger.record(path, "curve", "m", 0.00, n_calls=1294, n_cached=1294)

    by = ledger.by_experiment(path)
    assert list(by) == ["anchors", "curve"]      # first-appearance order
    assert by["curve"]["cost_usd"] == 4.6
    assert by["curve"]["n_runs"] == 2


def test_extra_fields_survive_the_round_trip(tmp_path):
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "curve", "m", 4.6, n_calls=1, n_cached=0, retry_of="anchors")
    assert json.loads(path.read_text())["retry_of"] == "anchors"


def test_reading_an_existing_ledger_written_without_the_estimated_flag(tmp_path):
    """Entries predating the flag are measurements, which is the safe default:
    it undercounts the estimated share rather than inventing one."""
    path = tmp_path / "spend.jsonl"
    path.write_text(json.dumps({
        "experiment": "anchors", "model": "m", "cost_usd": 2.31,
        "n_calls": 600, "n_cached": 6, "n_fresh": 594,
    }) + "\n")
    t = ledger.total(path)
    assert t["measured_usd"] == 2.31 and t["estimated_usd"] == 0.0


def test_a_run_whose_price_is_gone_is_neither_zero_nor_omitted(tmp_path):
    """judge-audit has three of these: 2150 calls whose price a cached re-run
    overwrote, with no same-experiment rate left to reconstruct from.

    Recording 0.0 would lower the total with a number that is false. Omitting
    the run would hide that the total is incomplete. Both make the ledger say
    something it does not know.
    """
    path = tmp_path / "spend.jsonl"
    ledger.record(path, "agreement", "m", 2.29, n_calls=800, n_cached=400)
    ledger.record(path, "rubric", "m", None, n_calls=750, n_cached=750,
                  unrecoverable=True,
                  note="cached re-run overwrote the figure; no rate to rebuild from")

    t = ledger.total(path)
    assert t["cost_usd"] == 2.29           # unchanged by the lost run
    assert t["is_lower_bound"] is True     # and flagged as incomplete
    assert t["n_unrecoverable_runs"] == 1
    assert t["unrecoverable_calls"] == 750
    assert t["n_runs"] == 2

    line = ledger.format_total(path)
    assert line.startswith("at least")
    assert "750 calls have no recoverable price" in line


def test_an_unrecoverable_entry_must_say_what_was_lost(tmp_path):
    with pytest.raises(ValueError, match="what was lost"):
        ledger.record(tmp_path / "s.jsonl", "a", "m", None,
                      n_calls=1, n_cached=0, unrecoverable=True)


def test_an_unrecoverable_entry_refuses_to_carry_a_figure(tmp_path):
    """Passing a number alongside the flag is a contradiction, and the number
    would be the part that gets read."""
    with pytest.raises(ValueError, match="carries no cost figure"):
        ledger.record(tmp_path / "s.jsonl", "a", "m", 3.5, n_calls=1, n_cached=0,
                      unrecoverable=True, note="lost")


def test_reconstructed_and_unrecoverable_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        ledger.record(tmp_path / "s.jsonl", "a", "m", None, n_calls=1, n_cached=0,
                      estimated=True, unrecoverable=True, note="both")


def test_a_missing_cost_without_the_flag_is_an_error_not_a_zero(tmp_path):
    with pytest.raises(ValueError, match="cost_usd is required"):
        ledger.record(tmp_path / "s.jsonl", "a", "m", None, n_calls=1, n_cached=0)
