"""California's Filing Memorandum, drafted from a run.

The instructions set what a memorandum has to hold: the purpose, every change,
the assumptions, and for each selection of premium trend, development, loss
trend and catastrophe why it is the most sound one. The engine knows what was
selected, what else was on offer and the reason someone recorded. Where no
reason was recorded, or only the insurer can say, the draft shows a gap instead
of a sentence that sounds like a reason.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..exhibits.california import NOT_APPLICABLE
from ..exhibits.filing import Package
from ..exhibits.sheet import Column, Exhibit, exhibit
from ..forms.ca_rate_template import defense_share
from ..run import growth
from ..run.filing import FilingRun
from .writeup import Drafting, Gap, Writeup

TITLE = "Filing Memorandum"
ANSWERS = {  # id -> (what to ask, who, where it is found); each becomes a paragraph of its own words
    "company": ("The insurer's name", "carrier", "the insurer"),
    "program": ("The name of the program", "carrier", "the insurer's last filing"),
    "purpose": ("Why the insurer is filing now, in one or two sentences", "carrier", "the insurer's management"),
    "rule changes": ("Every change to rating rules, one by one, or that there are none", "carrier", "the rule manual"),
    "form changes": ("Every change to policy forms, or that there are none", "carrier", "the policy forms"),
    "eligibility changes": ("Every change to eligibility guidelines, or that there are none", "carrier", "the eligibility guidelines"),
    "mix changes": ("Any change in the mix of business over the premium and loss trend periods, and how the selections allow for it, or that there was none", "carrier", "the insurer's underwriting and pricing teams"),
    "claims handling changes": ("Any change in claims handling, reserving or settlement speed over the experience and trend periods, or that there was none", "carrier", "the insurer's claims department"),
    "large losses": ("Any unusually large losses in the development and trend data and how they were treated, or that there were none", "carrier", "the insurer's claims department"),
}


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _reason(run: FilingRun, name: str, about: str) -> Any:
    """The recorded reason as a sentence, or a gap that asks for one."""
    c = run.choices.get(name)
    if c is not None and c.rationale.strip() and c.rationale.strip().lower() != "as filed":
        why = c.rationale.strip()
        return f"The reason for this selection: {why[:1].lower() + why[1:] if not why[:2].isupper() else why}{'' if why.endswith('.') else '.'}"
    return Gap(f"Why {about} is the most sound choice; record it as the reason for '{name}' in the run", "us", "the actuary's judgment", f"reason/{name}")


def _changes(run: FilingRun, say: Any) -> Exhibit:
    rows = []
    for c in run.settings.coverages:
        i = run[f"indication/{c}"]
        rows.append({"coverage": say(c), "low": i.permitted.minimum, "high": i.permitted.maximum, "filed": float(run[f"filed/{c}"].value), "key": c})
    table = exhibit("Memorandum changes", "Permitted and proposed changes by coverage", [
        Column("coverage", "Coverage", "text"), Column("low", "Lowest permitted", "percent", 1), Column("high", "Highest permitted", "percent", 1), Column("filed", "Proposed", "percent", 1), Column("key", "", "text")], rows,
        total={"filed": run["overall change"]["filed"]}, facts={"low": "lowest permitted change/{}", "high": "credibility weighted change/{}", "filed": "filed change/{}"}, by="key", total_facts={"filed": "overall filed change"},
        footnotes=["overall: weighted by adjusted earned premium, as on page 4 of the application"])
    from dataclasses import replace

    return replace(table, columns=table.columns[:-1], rows=tuple({k: v for k, v in r.items() if k != "key"} for r in table.rows))


def _basis(run: FilingRun, c: str) -> tuple[str, float, float] | None:
    """The other loss basis with its ultimate losses, beside those selected, over the experience years."""
    now = str(run.choices[f"loss basis/{c}"].value)
    other = "incurred" if now == "paid" else "paid"
    years = {y.year for y in run[f"indication/{c}"].exhibit.years}
    try:
        there = run.choose(f"loss basis/{c}", other, "engine", "comparison for the memorandum")
        mine, its = (sum(u.chain_ladder for u in r[f"ultimates/{c}"] if u.year in years) for r in (run, there))
    except (ValueError, KeyError):
        return None
    return (other, float(mine), float(its)) if mine > 0 and its > 0 else None


def memorandum(run: FilingRun, pack: Package, answers: Mapping[str, Any] | None = None, *, names: Mapping[str, str] | None = None) -> Writeup:
    """The draft. ``answers`` takes the ids of ``ANSWERS``, each in the words to be printed."""
    if run.settings.method != "california":
        raise ValueError("this memorandum explains California's formula; run the filing with method 'california'")
    answers, names, s = dict(answers or {}), dict(names or {}), run.settings
    odd = sorted(set(answers) - set(ANSWERS))
    if odd:
        raise KeyError(f"the memorandum has no place for {', '.join(odd)}")
    say = lambda c: names.get(c, c)
    said = lambda k: str(answers[k]) if answers.get(k) else Gap(*ANSWERS[k], id=k)
    known, extra = dict(pack.facts), {}
    cov = s.coverages
    data_age = (s.effective.year - s.valuation.year) * 12 + s.effective.month - s.valuation.month
    for c in cov:
        i, view = run[f"indication/{c}"], run[f"growth/{c}"]
        extra |= {f"years of data/{c}": len(i.exhibit.years)}
        pick = next((o for o in view.options if o.label == run[f"trend/{c}"].label), None) if view is not None else None
        if pick is not None:
            extra |= {f"trend credibility/{c}": pick.credibility, f"own loss trend/{c}": pick.own}
            nets = [o.net for o in view.options]
            extra |= {f"lowest allowed net trend/{c}": min(nets), f"highest allowed net trend/{c}": max(nets), f"net trend/{c}": pick.net}
        b = _basis(run, c)
        if b is not None:
            extra |= {f"other basis difference/{c}": b[2] / b[1] - 1, f"_other basis/{c}": b[0]}
    d = Drafting("memorandum", TITLE, [str(answers.get("company") or "[insurer]"), f"Private passenger automobile, {answers.get('program') or '[program]'}, California", f"Proposed effective date: {s.effective:%B %-d, %Y}"], known | extra)

    overall = float(run["overall change"]["filed"])
    d.section("purpose", "1. Purpose of the filing", f"This filing requests {'an overall rate change of {{overall filed change|percent 1+}}' if overall else 'no overall rate change'} for private passenger automobile insurance, effective {s.effective:%B %-d, %Y}.", said("purpose"),
              *(Gap(*ANSWERS[k], id=k) for k in ("company", "program") if not answers.get(k)))
    outside = [say(c) for c in run.not_permitted]
    # ---- every change: a change the memorandum does not mention is not approved
    d.section("changes", "2. Summary of all changes", "The Department approves only the changes a filing describes. This section lists all of them.")
    factor = [t.name for t in run.changed_tables if t.name not in run.current_plan.base_tables] if run.current_plan is not None else []
    d.section("rate changes", "Rates", _changes(run, say),
              *[Gap(f"The change to file for {say(c)}, and why; until then the highest permitted change stands in", "us", "the insurer's management", f"filed change/{c}") for c in run.undecided],
              (f"The proposed changes for {_join(outside)} lie outside the permitted range. A variance request has to support them." if outside else "Every proposed change lies within the range the Department's formula permits."),
              "Base rates change to deliver these amounts. Current and proposed base rates are in Exhibit 14." if any(e.id == "Exhibit 14 base rates" for e in pack.exhibits) else None,
              f"Rating factors also change in {len(factor)} tables. They are filed in the class plan that accompanies this application." if factor else "Rating factors do not change." if run.current_plan is not None else None, level=2)
    d.section("rule changes", "Rating rules", said("rule changes"), *[f"* {x}" for x in (pack.manual.rule_changes if pack.manual else ())], level=2)
    d.section("eligibility changes", "Eligibility guidelines", said("eligibility changes"), level=2)
    d.section("form changes", "Policy forms", said("form changes"), level=2)

    # ---- data
    accepted = dict(s.accepted) if isinstance(s.accepted, Mapping) else {}
    split = all(defense_share(run, c) is not None for c in cov)
    counts = {len(run[f"indication/{c}"].exhibit.years) for c in cov}
    years = f"{min(counts)} to {max(counts)} years by coverage" if len(counts) > 1 else f"{min(counts)} year{'s' if min(counts) > 1 else ''}"
    last = run[f"indication/{cov[0]}"].exhibit.years[-1].year
    d.section("data", "3. Data", f"The experience is California private passenger auto business of this program, evaluated as of {s.valuation:%B %-d, %Y}. The proposed effective date is {data_age} months later."
              + (" The Department asks for data no older than seven months when a filing is submitted." if data_age > 7 else ""),
              f"The recorded period holds {years}, ending with {last}. Section 8 shows the years and claims of each coverage.",
              "Losses are losses and defense and cost containment expense (DCCE)." + (" The two are developed together." if split else " The data does not separate the two."),
              f"Losses above {s.loss_cap:,.0f} per claim were removed from development and trend and returned through an excess load." if s.loss_cap is not None else "Losses were not capped.",
              "Adjusting and other expense is not included, because the Department's efficiency standard covers it.",
              *[f"* Data check accepted as it stands: {k}. {why}" for k, why in accepted.items()], said("large losses"), said("claims handling changes"))

    # ---- premium
    d.section("premium", "4. Premium")
    how = sorted({run[f"on-level/{c}"].label for c in cov})
    d.section("rate level", "Premium at current rates", f"Earned premium was brought to current rates by {_join(how)}, from the rate changes listed in Exhibit 2. Exhibit 4 shows the factors." if how != ["entered"] else "Earned premium was brought to current rates with the insurer's own factors, shown in Exhibit 4.", level=2)
    d.section("premium trend", "Premium trend", "Premium at current rates, per earned exposure (one insured car for one year), was measured over years that end each quarter, and an exponential curve was fitted to 8, 12, 16, 20 and 24 points. "
              "The number of points selected for each coverage is the number selected for its loss trend, because the Department asks for the same period in both. Exhibit 5 shows the data, all fits and the factors.",
              *[f"* {say(c)}: {{{{premium trend/{c}|percent 1+}}}} a year ({run[f'premium trend/{c}'].label})." for c in cov], said("mix changes"), level=2)

    # ---- development
    d.section("development", "5. Loss development", "Losses were developed to ultimate with annual triangles, without catastrophes. Exhibit 7 shows the triangles and factors.")
    for c in cov:
        dev = run[f"development/{c}"]
        other = f"other basis difference/{c}" in extra
        d.section(f"development/{c}", say(c), f"{dev.basis.capitalize()} losses were developed with '{dev.label}' factors. The factor beyond {dev.triangle.ages[-1]} months is {{{{tail/{c}|factor 3}}}}.",
                  f"{extra[f'_other basis/{c}'].capitalize()} losses give ultimate losses that differ from these by {{{{other basis difference/{c}|percent 1+}}}} over the recorded period." if other else None,
                  *[x for x in (_reason(run, f"development/{c}", ""), _reason(run, f"loss basis/{c}", "")) if isinstance(x, str)], level=2)
    # one question for all coverages that made the same choice without a reason
    unsaid: dict[tuple[str, str], list[str]] = {}
    for c in cov:
        dev = run[f"development/{c}"]
        for name, label in (("development", f"'{dev.label}' factors"), ("loss basis", f"{dev.basis} losses")):
            if isinstance(_reason(run, f"{name}/{c}", ""), Gap):
                unsaid.setdefault((name, label), []).append(say(c))
    if unsaid:
        d.section("development reasons", "Reasons for the development selections", *(Gap(f"Why {label} are the most sound choice for {_join(who)}; record it as the reason for the {name} choice", "us", "the actuary's judgment", f"reason/{name}/{label}") for (name, label), who in unsaid.items()), level=2)

    # ---- loss trend
    thin = [c for c in cov if extra.get(f"trend credibility/{c}", 1.0) < 1.0]
    blended, alone = [say(c) for c in thin if c in run.sources.industry], [say(c) for c in thin if c not in run.sources.industry]
    d.section("loss trend", "6. Loss trend", "Frequency (claims per earned exposure) and severity (paid losses and DCCE per closed claim) were measured over years that end each quarter. "
              "Exponential curves were fitted to 8, 12, 16, 20 and 24 points. Catastrophes are not in the data. Trend data is by calendar quarter of payment while development data is by accident year, so the two do not add to the same totals. Exhibit 8 shows the data and all fits.",
              f"The trends for {_join(blended)} are weighted with industry data (ISO Fast Track) by the square root rule, because fewer than 6,000 claims are in the trend period." if blended else None,
              f"{_join(alone)} {'has' if len(alone) == 1 else 'have'} fewer than 6,000 claims in the trend period." if alone else None,
              Gap(f"Industry loss trend data for {_join(alone)}, to weight with the coverage's own trend", "carrier", "ISO Fast Track for California", "industry losses") if alone else None)
    for c in cov:
        t, view = run[f"trend/{c}"], run[f"growth/{c}"]
        ok = growth.points_in(t.label) in growth.CALIFORNIA_WINDOWS.points and f"trend credibility/{c}" in extra
        d.section(f"loss trend/{c}", say(c), f"Selected: {{{{loss trend/{c}|percent 1+}}}} a year, from {t.label}." + (f" The coverage's own data has {{{{trend credibility/{c}|percent}}}} credibility." if ok else ""),
                  f"After premium trend, the trends the Department allows run from {{{{lowest allowed net trend/{c}|percent 1+}}}} to {{{{highest allowed net trend/{c}|percent 1+}}}} a year. The selected one is {{{{net trend/{c}|percent 1+}}}}." if ok else
                  Gap(f"A loss trend for {say(c)} that the Department allows", "us", "FilingRun.choose_growth", f"loss trend/{c}"),
                  _reason(run, f"loss trend/{c}", f"'{t.label}' for {say(c)}"), level=2)

    # ---- catastrophes, credibility, the rest of the formula
    cats = [c for c in cov if f"catastrophe ratio/{c}" in known and known[f"catastrophe ratio/{c}"]]
    d.section("catastrophe", "7. Catastrophes", *([f"* {say(c)}: {{{{catastrophe ratio/{c}|percent 2}}}} of premium, {run[f'loads/{c}']['catastrophe'].label}." for c in cats] or ["No catastrophe adjustment is made."]),
              "Exhibit 9 shows catastrophe losses by year." if cats else None, *[_reason(run, f"catastrophe ratio/{c}", f"the catastrophe ratio for {say(c)}") for c in cats])
    z = exhibit("Memorandum credibility", "Credibility by coverage", [Column("coverage", "Coverage", "text"), Column("years", "Years"), Column("claims", "Incurred claims"), Column("z", "Credibility", "percent", 0), Column("complement", "Complement", "percent", 1)],
                [{"coverage": say(c), "years": len(run[f"indication/{c}"].exhibit.years), "claims": run[f"indication/{c}"].claims, "z": run[f"indication/{c}"].credibility, "complement": run[f"indication/{c}"].complement} for c in cov])
    d.section("credibility", "8. Credibility", "Full credibility takes {{full credibility claims|number}} incurred claims, the standard in 10 CCR 2644.23. Incurred claims are reported claims less those closed without payment. Partial credibility is the square root of the claims over the standard.",
              "The number of years follows 10 CCR 2642.6: the latest years until the data is fully credible, at most three, and more only while three years are less than 25% credible." if s.years is None else None,
              "The complement is the net trend since the current rates took effect, as the regulation sets it.", z)
    d.section("range", "9. Permitted range", "The lowest and highest permitted changes follow the Prior Approval Rate Template, which is attached. Its efficiency standard, leverage factor, reserves ratios and rates of return are the Department's published figures.",
              "The factors in the exhibits enter the template unrounded.")
    inforce = pack.impact
    if inforce is not None:
        high = int((inforce.change > 0.25 + 1e-12).sum())
        d.facts = d._writer.facts = d.facts | {"policies above 25%": high, "highest increase": float(inforce.change.max()), "lowest change": float(inforce.change.min())}
        d.section("customers", "10. Effect on customers", "{{policies in force|number}} policies were priced on the current and the proposed rates. Changes run from {{lowest change|percent 1+}} to {{highest increase|percent 1+}}. Exhibit 20 shows them in steps of 5%.",
                  "{{policies above 25%|number}} policies rise by more than 25%. Exhibit 20 shows what they have in common." if high else "No policy rises by more than 25%.")
    else:
        d.section("customers", "10. Effect on customers", Gap("Exhibit 20: every policy in force priced on the current and proposed rates", "carrier", "the rating plan and a list of policies in force", "policies in force"))
    models = sorted({x.model for x in run.studies if x.model})
    d.section("models", "11. Models", f"These models support the filing: {_join(models)}. Page 12 of the application describes each one." if models else "No model was used to develop the proposed rates.")
    d.section("exhibits", "12. Exhibits that do not apply", *[f"* {x}" for x in NOT_APPLICABLE.values()], "* Exhibit 13, Variance Request, does not apply: no variance is requested." if not outside else None)
    return d.done()


def with_memorandum(pack: Package, memo: Writeup) -> Package:
    """The package knowing the numbers only the memorandum uses, so its check covers them too."""
    from dataclasses import replace

    return replace(pack, facts={**{k: v for k, v in memo.facts.items() if not k.startswith("_")}, **pack.facts})


__all__ = ["ANSWERS", "TITLE", "memorandum", "with_memorandum"]
