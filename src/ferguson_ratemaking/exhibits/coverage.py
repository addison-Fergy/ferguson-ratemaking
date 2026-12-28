"""A worksheet for choosing one coverage's growth rate. It is for the people deciding and is not part of the filing."""
from __future__ import annotations

from ..run.coverage import coverage_view
from ..run.filing import FilingRun
from .sheet import Column, Exhibit, exhibit


def growth_worksheet(run: FilingRun, coverage: str) -> Exhibit:
    """The allowed growth rates, what each does, the band of past misses, and the reasoning."""
    v = coverage_view(run, coverage)
    say = lambda o: ", ".join(x for x in ("recommended" if o.recommended else "", "chosen" if o.chosen else "", "outside the band" if o.in_band is False else "") if x)
    rows = [{"trend": o.trend, "loss": o.loss, "premium": o.premium, "net": o.net, "z": o.credibility, "change": o.change, "overall": o.overall, "mark": say(o)} for o in v.options]
    if v.chosen is None:
        rows.append({"trend": "entered by hand", "loss": v.loss, "premium": v.premium, "net": v.net, "change": v.change, "overall": v.overall, "mark": "chosen"})
    notes = []
    if v.growth_band is not None and v.change_band is not None:
        g, c = v.growth_band, v.change_band
        notes.append(f"eight times in ten, net growth ended up between {g.low:+.0%} and {g.high:+.0%} a year, and the change it called for between {c.low:+.0%} and {c.high:+.0%}; from {g.basis}")
    notes += [f"why: {x}" for x in v.reasons] + [f"also: {x}" for x in v.evidence] + [v.industry.note]
    notes += [f"{x.by} says: {x.text}" + (f" (growth {x.leaning})" if x.leaning else "") + (f", from {x.source}" if x.source else "") for x in v.context]
    d = next((d for d in v.decisions if d.item == f"loss trend/{coverage}"), None)
    if v.needs_choice:
        notes.append("someone still has to choose, with a reason")
    elif d is not None:
        notes.append(f"chosen by {d.chosen_by}" + (f": {d.reason}" if d.reason else "") + (f"; approved by {d.approved_by}, {d.approved_when}" if d.status == "approved" else "; not approved as it stands"))
    return exhibit(f"Growth worksheet, {coverage}", f"Growth rates to choose from, {coverage}", [
        Column("trend", "Loss trend", "text"), Column("loss", "Losses", "percent", 1), Column("premium", "Premium", "percent", 1), Column("net", "Net growth", "percent", 1),
        Column("z", "Credibility", "percent", 0), Column("change", f"Change, {coverage}", "percent", 1), Column("overall", "Change, all coverages", "percent", 1), Column("mark", "", "text")],
        rows, footnotes=notes)
