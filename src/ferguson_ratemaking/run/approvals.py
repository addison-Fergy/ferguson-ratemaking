"""Who approved each judgment, and whether what they approved is still what the run says.

An approval is tied to the number a judgment came out at and to the evidence
behind it. Change either, by hand or through new data, and the approval no
longer counts until someone looks again. Going back to what was approved
restores it. A draft needs no approvals; a final package needs all of them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..plan.charged import NAME as CHARGED
from .choices import DEFAULT, Pick
from .graph import content_hash

SETTINGS = "settings"
MANUAL = "rate manual check"
TOTAL = "loss total check"


@dataclass(frozen=True)
class Approval:
    item: str
    number: str  # fingerprint of the value approved
    evidence: str  # fingerprint of what it rested on
    by: str
    when: str
    note: str = ""
    shown: str = ""  # the value approved, in words
    chosen_by: str = ""  # who made the choice that was approved
    reason: str = ""  # and their reason


@dataclass(frozen=True)
class Review:
    item: str
    value: Any  # what is being approved, as the run resolves it
    shown: str
    status: str  # approved | changed | evidence changed | open
    by: str = ""
    when: str = ""
    note: str = ""
    chosen_by: str = ""  # who made the choice as it stands; the engine's own starting points say so
    reason: str = ""

    @property
    def approved(self) -> bool:
        return self.status == "approved"


def items(run: Any) -> dict[str, tuple[Any, Any]]:
    """Everything a person answers for: item -> (what it came out at, the evidence)."""
    out: dict[str, tuple[Any, Any]] = {}
    for name in run.choices:
        out[name] = _resolved(run, name)
    s = run.settings
    out[SETTINGS] = ({f: getattr(s, f) for f in s.__dataclass_fields__ if f != "accepted"}, None)
    report = run["data checks"]
    for check, reason in (s.accepted or {}).items():
        found = [(e.message, e.rows) for e in report.exceptions if e.check == check]
        if check == CHARGED and "rate manual check" in run.graph.steps:
            found = [(run["rate manual check"].message, ())]
        out[f"accepted data error/{check}"] = (reason, found)
    warnings = [(e.check, e.message) for e in report.exceptions if e.severity != "error"]
    if warnings:
        out["data warnings"] = (warnings, None)
    if not any(k.partition("@")[0] == "loss_report" for k in run.reports):  # a small book net of reinsurance looks like any other
        out[TOTAL] = ("not checked: no loss total from the financial statements was given, and losses net of reinsurance or partly missing may not show without one", None)
    if "proposed plan" in run.graph.steps:
        manual = run["rate manual check"] if "rate manual check" in run.graph.steps else None
        if manual is None or manual.status == "too few":  # nobody has shown that the manual gives today's premiums
            out[MANUAL] = ("not checked: no premiums charged were given" if manual is None else manual.message, None)
    splits = [(x.item, x.message) for x in run.concerns if x.item.startswith("expenses/")]
    if splits:
        out["expense warnings"] = (splits, None)
    if run.new_plan is not None:
        out["new plan"] = (run.new_plan, None)
    for t in run.new_factors:
        out[f"new table/{t.name}"] = (t, None)
    return out


def _resolved(run: Any, name: str) -> tuple[Any, Any]:
    """A pick is approved as the number it gives, so new data that moves it reopens it."""
    value = run.choices[name].value
    kind, _, of = name.partition("/")
    if kind == "factors":
        f = run[f"factors/{of}"]
        return f.values, f.evidence
    if kind == "profit provision":
        d = run["profit provision"]
        return d.value, dict(d.alternatives)
    if kind in ("development", "tail", "loss basis"):
        d = run[f"development/{of}"]
        return {"development": d.selected, "tail": d.tail, "loss basis": value}[kind], (d.triangle, dict(d.averages))
    if kind == "loss trend":
        t = run[f"trend/{of}"]
        notes = tuple(x.id for x in run.context if of in x.coverages)  # what the carrier knows is evidence too
        return t.annual, (t.data, notes) if notes else t.data
    if kind == "on-level method":
        d = run[f"on-level/{of}"]
        return d.value, dict(d.alternatives)
    if kind in ("excess load", "catastrophe ratio"):
        d = run[f"loads/{of}"]["excess" if kind == "excess load" else "catastrophe"]
        return d.value, dict(d.alternatives)
    if kind in ("ultimate method", "expected loss ratio"):
        u = run[f"ultimates/{of}"]
        # the answer is this method's ultimates; the others, and the reported losses, are what it was chosen from
        return (value, tuple(y.selected for y in u)), u
    if kind == "complement":
        return run[f"indication/{of}"].complement, None
    if kind == "fixed expense":
        return run[f"indication/{of}"].pure_premium.fixed_expense, run[f"expenses/{of}"].fixed_per_exposure
    if kind == "filed change":
        i = run[f"indication/{of}"]
        return float(run[f"filed/{of}"].value), (i.indicated_change, i.credibility_weighted_change, i.permitted)
    if kind == "premium trend":
        t = run[f"premium trend/{of}"]
        return t.annual, t.data
    return value, None


def _shown(run: Any, name: str, value: Any) -> str:
    if name in run.choices:
        chosen = run.choices[name].value
        text = str(chosen.label if isinstance(chosen, Pick) else chosen)
        return f"{text}: {value:.4g}" if not isinstance(chosen, float) and isinstance(value, float) else text
    return {SETTINGS: "the run's settings", "data warnings": f"{len(value)} open warnings" if isinstance(value, list) else "",
            "expense warnings": f"{len(value)} coverages" if isinstance(value, list) else "",
            "new plan": getattr(value, "name", "")}.get(name, value if isinstance(value, str) else getattr(value, "name", ""))


def _made(run: Any, name: str) -> tuple[str, str]:
    """Who made the choice, and why. Items that are not choices have neither."""
    c = run.choices.get(name)
    if c is None:
        return "", ""
    return c.source, "; ".join(x for x in (c.rationale.strip(), *(f"{' / '.join(map(str, cells))}: {why}" for cells, _, why in getattr(c.value, "by_hand", ()) if why)) if x)


def review(run: Any) -> tuple[Review, ...]:
    given = {a.item: a for a in run.approvals}
    out = []
    for name, (value, evidence) in items(run).items():
        a = given.get(name)
        shown = _shown(run, name, value)
        by, why = _made(run, name)
        if a is None:
            out.append(Review(name, value, shown, "open", chosen_by=by, reason=why))
            continue
        status = "changed" if content_hash(value) != a.number else "evidence changed" if content_hash(evidence) != a.evidence else "approved"
        out.append(Review(name, value, shown, status, a.by, a.when, a.note, by, why))
    return tuple(out)


def approve(run: Any, names: list[str], by: str, when: str, note: str = "") -> tuple[Approval, ...]:
    if not by.strip() or by == DEFAULT:
        raise ValueError("an approval needs the name of the person who gives it")
    known = items(run)
    unknown = [n for n in names if n not in known]
    if unknown:
        raise KeyError(f"there is nothing called {', '.join(unknown)} to approve")
    new = {n: Approval(n, content_hash(known[n][0]), content_hash(known[n][1]), by, when, note, _shown(run, n, known[n][0]), *_made(run, n)) for n in names}
    return (*(a for a in run.approvals if a.item not in new), *new.values())
