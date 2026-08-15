"""A reporting checklist that fills itself in.

Reporting guidelines are tick-boxes: the authors of a study confirm they
reported each item. That works, for what it is. What it cannot do is notice that
an item was reported *and wrong* -- a study can state its sample size, name its
validation scheme, report a held-out score, tick every box, and still publish a
number inflated by 0.15 because the predictors were chosen before the split.

So the items here are not questions to answer. They are quantities to compute,
each with a rule that turns the number into a verdict. Supply the evidence, get
a filled report and a list of what failed.

Three verdicts, and the third one is the reason this exists:

    pass             the number clears the rule
    flag             it does not, and the value says by how much
    not assessable   the evidence needed was not supplied

**An unsupplied item is never a pass.** A checklist that silently treats "we did
not measure this" as "this is fine" is worse than no checklist, because it
launders the omission into a tick. This one names the gap instead.

That is the same rule :mod:`notproven.interval` applies to an interval that could
not be estimated, and for the same reason: absence of evidence arriving as a
passing result is the failure both modules exist to prevent. Here it is a
verdict of ``not assessable``; there it is ``verdict() == NOT_ESTIMATED`` and an
accessor that raises rather than return ``False``.

Extracted from ``prognostic-optimism``, which applies it to TRIPOD's reporting
topics. The rules and thresholds live with the caller -- what is general is the
shape: declare the evidence an item needs, compute a verdict only when it is all
there, and refuse to guess otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PASS = "pass"
FLAG = "flag"
NOT_ASSESSABLE = "not assessable"

#: How each verdict prints in a rendered table.
MARK = {PASS: "PASS", FLAG: "**FLAG**", NOT_ASSESSABLE: "_not assessable_"}


@dataclass(frozen=True)
class Finding:
    """What a rule returns: whether it cleared, and the number behind that."""

    passed: bool
    value: str = ""
    detail: str = ""


@dataclass(frozen=True)
class Item:
    """One checklist item: what it needs, and what it does with it.

    ``requires`` names the evidence fields the rule reads. They are checked
    before the rule runs, so a rule never has to defend itself against
    ``None`` -- and, more usefully, a missing field produces ``not assessable``
    with ``guidance`` attached rather than an exception or a silent pass.
    """

    key: str
    topic: str
    question: str
    requires: Tuple[str, ...]
    rule: Callable[[Any], Finding]
    #: Shown when the item cannot be assessed. Says what to supply and, where it
    #: matters, why a declaration would not be a substitute for measuring it.
    guidance: str = ""


@dataclass(frozen=True)
class Check:
    """One filled-in item.

    The identifier is ``item`` rather than ``key`` because that is what the
    domain calls it -- a TRIPOD item, a CONSORT item -- and what a rendered
    report and a results file call it. `Item.key` stays `key`: there it is the
    declaration's handle, and `Item(item=...)` reads like a stutter.
    """

    item: str
    topic: str
    question: str
    verdict: str
    value: Optional[str] = None
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "item": self.item,
            "topic": self.topic,
            "question": self.question,
            "verdict": self.verdict,
            "value": self.value,
            "detail": self.detail,
        }


def _has(evidence: Any, name: str) -> bool:
    """Whether the evidence *declares* this field, supplied or not."""
    if isinstance(evidence, dict):
        return name in evidence
    return hasattr(evidence, name)


def _get(evidence: Any, name: str):
    if isinstance(evidence, dict):
        return evidence.get(name)
    return getattr(evidence, name, None)


@dataclass
class Report:
    """The filled checklist, plus the counts nobody should have to re-derive."""

    checks: List[Check] = field(default_factory=list)

    @property
    def n_pass(self) -> int:
        return sum(1 for c in self.checks if c.verdict == PASS)

    @property
    def n_flag(self) -> int:
        return sum(1 for c in self.checks if c.verdict == FLAG)

    @property
    def n_not_assessable(self) -> int:
        return sum(1 for c in self.checks if c.verdict == NOT_ASSESSABLE)

    @property
    def flagged(self) -> List[str]:
        return [c.item for c in self.checks if c.verdict == FLAG]

    @property
    def not_assessable(self) -> List[str]:
        return [c.item for c in self.checks if c.verdict == NOT_ASSESSABLE]

    @property
    def clean(self) -> bool:
        """No flags *and* nothing unassessed.

        Both count. A checklist with four flags and a checklist with four items
        nobody measured are not the same document, but neither one is clean.
        """
        return not self.flagged and not self.not_assessable

    def summarise(self) -> dict:
        return {
            "n_items": len(self.checks),
            "n_pass": self.n_pass,
            "n_flag": self.n_flag,
            "n_not_assessable": self.n_not_assessable,
            "flagged": self.flagged,
            "not_assessable": self.not_assessable,
        }

    def as_dict(self) -> dict:
        return {
            "summary": self.summarise(),
            "checks": [c.as_dict() for c in self.checks],
        }

    def render_markdown(self, title: str) -> str:
        """A report someone can paste into a supplement, with the numbers in it."""
        lines = [
            f"# {title}",
            "",
            f"{self.n_pass} pass, **{self.n_flag} flagged**, "
            f"{self.n_not_assessable} not assessable, of {len(self.checks)} items.",
            "",
            "Verdicts are computed from the analysis, not asserted by its "
            "author. An item with no evidence behind it is never a pass.",
            "",
            "| | Topic | Question | Verdict | Measured |",
            "|---|---|---|---|---|",
        ]
        for c in self.checks:
            lines.append(
                f"| {c.item} | {c.topic} | {c.question} | {MARK[c.verdict]} | "
                f"{c.value or '--'} |"
            )
        lines += ["", "## Notes", ""]
        for c in self.checks:
            if c.detail:
                lines.append(f"**{c.item}** ({MARK[c.verdict]}) {c.detail}")
                lines.append("")
        return "\n".join(lines)


class Checklist:
    """A set of items, applied to evidence.

    Item keys must be unique: they are how a flag is referred to afterwards, and
    two items sharing one makes the summary ambiguous exactly when it matters.
    """

    def __init__(self, items: Sequence[Item]):
        seen: Dict[str, int] = {}
        for item in items:
            seen[item.key] = seen.get(item.key, 0) + 1
        duplicates = sorted(k for k, n in seen.items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate item keys: {', '.join(duplicates)}")
        self.items = list(items)

    def apply(self, evidence: Any) -> Report:
        """Run every rule against ``evidence`` and return the filled checklist.

        A field named in ``requires`` that the evidence does not declare at all
        raises, rather than becoming ``not assessable``. The two look identical
        in a rendered report and mean opposite things: one says the analysis did
        not measure something, the other says the checklist is misconfigured and
        will keep saying "not measured" no matter what anyone supplies. A typo
        in a field name would otherwise be indistinguishable from an honest gap.
        """
        report = Report()
        for item in self.items:
            unknown = [f for f in item.requires if not _has(evidence, f)]
            if unknown:
                raise AttributeError(
                    f"item {item.key} requires {unknown}, which the evidence does "
                    f"not define. This is a misconfigured checklist, not missing "
                    f"evidence -- it would report 'not assessable' forever."
                )

            missing = [f for f in item.requires if _get(evidence, f) is None]
            if missing:
                report.checks.append(Check(
                    item.key, item.topic, item.question, NOT_ASSESSABLE,
                    detail=item.guidance,
                ))
                continue

            found = item.rule(evidence)
            report.checks.append(Check(
                item.key, item.topic, item.question,
                PASS if found.passed else FLAG,
                found.value or None, found.detail,
            ))
        return report
