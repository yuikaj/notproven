"""The rule that matters is that missing evidence never passes, so that gets
tested first and from several directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pytest

from notproven.checklist import (
    FLAG,
    NOT_ASSESSABLE,
    PASS,
    Check,
    Checklist,
    Finding,
    Item,
)


@dataclass
class Evidence:
    n_events: Optional[int] = None
    n_predictors: Optional[int] = None
    calibration_error: Optional[float] = None


def epv_rule(e) -> Finding:
    epv = e.n_events / e.n_predictors
    return Finding(epv >= 10, f"{epv:.2f} events per predictor",
                   f"{e.n_events} events, {e.n_predictors} predictors.")


EPV = Item(
    key="S1", topic="Sample size",
    question="At least 10 events per predictor?",
    requires=("n_events", "n_predictors"),
    rule=epv_rule,
    guidance="Supply n_events and n_predictors.",
)

CALIB = Item(
    key="R2", topic="Performance",
    question="Are the predicted probabilities calibrated?",
    requires=("calibration_error",),
    rule=lambda e: Finding(e.calibration_error <= 0.10,
                           f"worst bin off by {e.calibration_error:.3f}"),
    guidance="Discrimination does not imply calibration.",
)


def test_unsupplied_evidence_is_never_a_pass():
    """The rule the module exists for.

    A checklist that reads "we did not measure this" as "this is fine" is worse
    than no checklist: it launders the omission into a tick.
    """
    report = Checklist([EPV]).apply(Evidence(n_events=100))  # n_predictors absent
    assert report.checks[0].verdict == NOT_ASSESSABLE
    assert report.checks[0].verdict != PASS
    assert report.n_pass == 0


def test_the_gap_is_named_rather_than_left_blank():
    report = Checklist([EPV]).apply(Evidence())
    assert report.checks[0].detail == "Supply n_events and n_predictors."
    assert report.not_assessable == ["S1"]


def test_a_rule_that_clears_its_threshold_passes_with_the_number_attached():
    report = Checklist([EPV]).apply(Evidence(n_events=1143, n_predictors=15))
    check = report.checks[0]
    assert check.verdict == PASS
    assert check.value == "76.20 events per predictor"
    assert "1143 events" in check.detail


def test_a_rule_that_fails_says_by_how_much():
    report = Checklist([EPV]).apply(Evidence(n_events=30, n_predictors=15))
    assert report.checks[0].verdict == FLAG
    assert report.checks[0].value == "2.00 events per predictor"
    assert report.flagged == ["S1"]


def test_a_field_the_evidence_does_not_define_is_a_configuration_error():
    """Not the same as missing evidence, and they look identical in a report.

    One says the analysis did not measure something. The other says the
    checklist is misconfigured and will keep saying "not measured" no matter
    what anyone supplies -- a typo in a field name, silently indistinguishable
    from an honest gap.
    """
    typo = Item(key="X", topic="t", question="q",
                requires=("n_evnts",), rule=lambda e: Finding(True))
    with pytest.raises(AttributeError, match="misconfigured checklist"):
        Checklist([typo]).apply(Evidence(n_events=100))


def test_evidence_can_be_a_plain_dict():
    """So a rule can be applied to an analysis this codebase did not run."""
    item = Item(key="S1", topic="t", question="q", requires=("n_events",),
                rule=lambda e: Finding(e["n_events"] > 0, str(e["n_events"])))
    assert Checklist([item]).apply({"n_events": 5}).n_pass == 1
    assert Checklist([item]).apply({"n_events": None}).n_not_assessable == 1
    with pytest.raises(AttributeError):
        Checklist([item]).apply({"other": 1})


def test_duplicate_keys_are_refused():
    """Keys are how a flag is referred to afterwards."""
    with pytest.raises(ValueError, match="duplicate item keys: S1"):
        Checklist([EPV, EPV])


def test_clean_requires_both_no_flags_and_nothing_unassessed():
    """Four flags and four unmeasured items are different documents. Neither is
    a clean one."""
    full = Evidence(n_events=1143, n_predictors=15, calibration_error=0.04)
    assert Checklist([EPV, CALIB]).apply(full).clean

    flagged = Evidence(n_events=30, n_predictors=15, calibration_error=0.04)
    assert not Checklist([EPV, CALIB]).apply(flagged).clean

    partial = Evidence(n_events=1143, n_predictors=15)
    report = Checklist([EPV, CALIB]).apply(partial)
    assert report.n_flag == 0
    assert not report.clean


def test_summary_counts_add_up():
    ev = Evidence(n_events=30, n_predictors=15)
    s = Checklist([EPV, CALIB]).apply(ev).summarise()
    assert s["n_items"] == s["n_pass"] + s["n_flag"] + s["n_not_assessable"] == 2
    assert s["flagged"] == ["S1"] and s["not_assessable"] == ["R2"]


def test_rendered_report_carries_the_numbers_and_the_disclaimer():
    ev = Evidence(n_events=30, n_predictors=15)
    text = Checklist([EPV, CALIB]).apply(ev).render_markdown("TRIPOD audit")
    assert "# TRIPOD audit" in text
    assert "2.00 events per predictor" in text
    assert "**FLAG**" in text and "_not assessable_" in text
    assert "never a pass" in text


def test_items_keep_their_declared_order():
    """The order is the argument: a reader follows it from participants to
    conclusions, not from worst verdict to best."""
    ev = Evidence(n_events=30, n_predictors=15, calibration_error=0.5)
    report = Checklist([CALIB, EPV]).apply(ev)
    assert [c.item for c in report.checks] == ["R2", "S1"]


def test_as_dict_round_trips_every_verdict():
    ev = Evidence(n_events=30, n_predictors=15)
    d = Checklist([EPV, CALIB]).apply(ev).as_dict()
    assert d["summary"]["n_flag"] == 1
    assert {c["verdict"] for c in d["checks"]} == {FLAG, NOT_ASSESSABLE}
