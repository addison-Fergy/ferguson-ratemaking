"""Every exhibit of a filing run, and one check over all of them.

``package`` turns a finished ``FilingRun`` into exhibits, rate pages, rate
impact and sample risks. ``Package.check`` then compares them with each other,
with the run, and with any other document's numbers (a memo, a state form).
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from ..plan.balance import Rebalance, rebalance
from ..plan.rater import rate
from ..run.choices import Pick, Selected
from ..run.filing import FilingRun, term_mix
from ..run.steps_indication import coverage_weights
from .california import premium_trend_exhibits, state_exhibits
from .consistency import ConsistencyReport, Mismatch, check_consistency
from .factors import FactorSupport, factor_support
from .impact import Impact, SampleRisk, check_samples, dislocation_exhibit, driver_exhibit, policy_impact, sample_risks, sample_summary
from .pages import RateManual, check_pages, plan_from_pages, rate_fact, rate_manual
from .sheet import Column, Exhibit, Mark, Statement, exhibit

Doc = Exhibit | Sequence[Statement]


def _weights(run: FilingRun) -> dict[str, float]:
    return coverage_weights(run, run.settings.coverages)


def facts(run: FilingRun) -> dict[str, Any]:
    """The run's own numbers, by the names exhibits use."""
    out: dict[str, Any] = {"profit provision": float(run["profit provision"].value), "full credibility claims": float(run.choices["full credibility claims"].value)}
    overall = run["overall change"]
    out |= {"overall indicated change": overall["indicated"], "overall credibility weighted change": overall["credibility weighted"], "overall filed change": overall["filed"]}
    w = _weights(run)
    out["premium at current rates"] = sum(w.values())
    for c in run.settings.coverages:
        i, e, d, t = run[f"indication/{c}"], run[f"expenses/{c}"], run[f"development/{c}"], run[f"trend/{c}"]
        out |= {f"premium at current rates/{c}": w[c], f"indicated change/{c}": i.indicated_change, f"credibility/{c}": i.credibility, f"claims/{c}": i.claims,
                f"complement/{c}": i.complement, f"credibility weighted change/{c}": i.credibility_weighted_change, f"filed change/{c}": float(run[f"filed/{c}"].value),
                f"loss ratio/{c}": i.loss_ratio, f"fixed expense/{c}": e.fixed, f"variable expense/{c}": e.variable, f"ulae/{c}": e.ulae, f"loss trend/{c}": t.annual,
                f"premium trend/{c}": run[f"premium trend/{c}"].annual, f"excess load/{c}": i.excess_load, f"catastrophe ratio/{c}": i.cat_ratio,
                f"permissible loss ratio/{c}": i.exhibit.variable_permissible_loss_ratio, f"tail/{c}": d.tail}
        if i.pure_premium is not None:
            p = i.pure_premium
            out |= {f"pure premium/{c}": p.loss, f"fixed expense per exposure/{c}": p.fixed_expense, f"indicated average rate/{c}": p.indicated_rate, f"average premium at current rates/{c}": p.current_rate}
        if i.permitted is not None:
            out[f"lowest permitted change/{c}"] = i.permitted.minimum
        out |= {f"development to ultimate/{c}/{a}": f for a, f in zip(d.triangle.ages, d.to_ultimate)}
        for u in run[f"ultimates/{c}"]:
            out |= {f"reported/{c}/{u.year}": u.reported, f"ultimate/{c}/{u.year}": u.selected}
        for y, p in run[f"premium/{c}"].earned_premium.items():
            out[f"earned premium/{c}/{y}"] = float(p)
        out |= {f"on-level factor/{c}/{y}": float(f) for y, f in run[f"on-level/{c}"].value.items()}
    return out


# ---- indication exhibits ---------------------------------------------------------

def summary_exhibit(run: FilingRun) -> Exhibit:
    f = facts(run)
    cols = [Column("coverage", "Coverage", "text"), Column("premium", "Premium at current rates", "money", adds=True), Column("indicated", "Indicated", "percent", 1),
            Column("credibility", "Credibility", "percent", 0), Column("complement", "Complement", "percent", 1), Column("weighted", "Credibility weighted", "percent", 1),
            Column("filed", "Filed", "percent", 1)]
    names = {"premium": "premium at current rates", "indicated": "indicated change", "credibility": "credibility", "complement": "complement",
             "weighted": "credibility weighted change", "filed": "filed change"}
    return exhibit("Summary", "Summary of indicated and filed changes", cols,
                   [{"coverage": c} | {k: f[f"{n}/{c}"] for k, n in names.items()} for c in run.settings.coverages],
                   total={"indicated": f["overall indicated change"], "weighted": f["overall credibility weighted change"], "filed": f["overall filed change"]},
                   footnotes=["overall changes are weighted by the latest year's premium at current rates" + (", trended and with fees, as the Department's application does" if run.settings.method == "california" else ""),
                              *([f"NOT DECIDED: the filed change for {', '.join(run.undecided)}. The highest permitted change stands in until someone chooses"] if run.undecided else [])], facts={k: f"{n}/{{}}" for k, n in names.items()},
                   total_facts={"premium": "premium at current rates", "indicated": "overall indicated change", "weighted": "overall credibility weighted change",
                                "filed": "overall filed change"})


def indication_exhibit(run: FilingRun, c: str) -> Exhibit:
    i = run[f"indication/{c}"]
    x, paid = i.exhibit, any(y.fees for y in i.exhibit.years)
    cols = [Column("year", "Year", "text", formula="(1)"), Column("premium", "Earned premium", "money", formula="(2)"), Column("level", "Current rate factor", "factor", 4, "(3)"),
            Column("ptrend", "Premium trend", "factor", 4, "(4)"), *([Column("fees", "Fees", "money", formula="(4a)", adds=True)] if paid else []),
            Column("projected", "Projected premium", "money", 0, "(2) x (3) x (4)" + (" + (4a)" if paid else ""), adds=True),
            Column("reported", "Reported loss and ALAE", "money", formula="(6)"), Column("dev", "To ultimate", "factor", 4, "(7)"), Column("trend", "Loss trend", "factor", 4, "(8)"),
            Column("ulae", "ULAE", "factor", 4, "(9)"), Column("losses", "Projected loss and LAE", "money", 0, "(6) x (7) x (8) x (9)", adds=True), Column("ratio", "Loss ratio", "percent", 1, "(10) / (5)")]
    rows = [{"year": str(y.year), "premium": y.earned_premium, "level": y.current_rate_level_factor, "ptrend": y.premium_trend_factor, "projected": y.projected_premium,
             "reported": y.reported_loss_and_alae, "dev": y.loss_development_factor, "trend": y.loss_trend_factor, "ulae": y.ulae_factor, "losses": y.projected_loss_and_lae,
             "ratio": y.projected_loss_ratio} | ({"fees": y.fees} if paid else {}) for y in x.years]
    return exhibit(f"Indication, {c}", f"Loss ratio by year, {c}", cols, rows, total={"ratio": x.weighted_loss_ratio},
                   facts={"premium": f"earned premium/{c}/{{}}", "level": f"on-level factor/{c}/{{}}"}, footnotes=["losses exclude catastrophes and amounts above the cap",
                   *([f"each year ends with {calendar.month_name[run.year_begins - 1]} of the year shown"] if run.year_begins != 1 else [])])


def change_exhibit(run: FilingRun, c: str) -> Exhibit:
    """From the losses to the filed change, line by line, by whichever method the run uses."""
    i, e = run[f"indication/{c}"], run[f"expenses/{c}"]
    profit = float(run["profit provision"].value)
    pct, usd, fac = ("percent", 1), ("money", 2), ("factor", 4)
    # name -> (label, value, fact, style, formula); formulas name other lines in braces
    lines: dict[str, tuple[str, Any, str | None, tuple[str, int], str]] = {}
    add = lambda key, label, value, fact=None, style=pct, how="": lines.__setitem__(key, (label, value, fact, style, how))
    outside = [(k, l, v, x) for k, l, v, x in (("modeled", "Modeled catastrophe", i.modeled_ratio, i.pure_premium and i.pure_premium.modeled),
                                                ("reinsurance", "Net cost of reinsurance", i.reinsurance_ratio, i.pure_premium and i.pure_premium.reinsurance)) if v]
    extra = "".join(f" + {{{k}}}" for k, *_ in outside)
    if i.pure_premium is not None:
        p = i.pure_premium
        add("own", "Loss and LAE per exposure, below the cap", p.loss, f"pure premium/{c}", usd)
        add("excess", "Excess load", i.excess_load, f"excess load/{c}")
        add("cat", "Catastrophe, from history", p.catastrophe, None, usd)
        for k, l, _, x in outside:
            add(k, l, x, None, usd)
        add("fixed", "Fixed expense per exposure", p.fixed_expense, f"fixed expense per exposure/{c}", usd)
        add("variable", "Variable expense", e.variable, f"variable expense/{c}")
        add("profit", "Profit provision", profit, "profit provision")
        add("plr", "Permissible loss ratio", i.exhibit.variable_permissible_loss_ratio, f"permissible loss ratio/{c}", pct, "1 - {variable} - {profit}")
        add("rate", "Indicated average rate", p.indicated_rate, f"indicated average rate/{c}", usd, "({own} x (1 + {excess}) + {cat}" + extra + " + {fixed}) / {plr}")
        add("now", "Average premium at current rates", p.current_rate, f"average premium at current rates/{c}", usd)
        add("indicated", "Indicated change", i.indicated_change, f"indicated change/{c}", pct, "{rate} / {now} - 1")
    else:
        add("own", "Loss and LAE ratio below the cap" if i.permitted is None else "Loss and defense cost ratio below the cap", i.exhibit.selected_loss_ratio)
        add("excess", "Excess load", i.excess_load, f"excess load/{c}")
        add("cat", "Catastrophe ratio", i.cat_ratio, f"catastrophe ratio/{c}")
        for k, l, v, _ in outside:
            add(k, l, v)
        add("lr", "Loss and LAE ratio" if i.permitted is None else "Loss and defense cost ratio", i.loss_ratio, f"loss ratio/{c}", pct, "{own} x (1 + {excess}) + {cat}" + extra)
        if i.permitted is None:
            add("fixed", "Fixed expense", e.fixed, f"fixed expense/{c}")
            add("variable", "Variable expense", e.variable, f"variable expense/{c}")
            add("profit", "Profit provision", profit, "profit provision")
            add("plr", "Permissible loss ratio", i.exhibit.variable_permissible_loss_ratio, f"permissible loss ratio/{c}", pct, "1 - {variable} - {profit}")
            add("indicated", "Indicated change", i.indicated_change, f"indicated change/{c}", pct, "({lr} + {fixed}) / {plr} - 1")
        else:
            b, q = i.permitted.band, run.settings.california[c]  # type: ignore[index]
            add("ancillary", "Ancillary income", q.ancillary_income)
            add("standard", "Efficiency standard", q.efficiency_standard)
            add("fixed", "Fixed investment income factor", b.fixed_investment_income, None, fac)
            add("var", "Variable investment income factor", b.variable_investment_income, None, fac)
            add("pmax", "Highest profit factor", b.max_profit, None, fac)
            add("pmin", "Lowest profit factor", b.min_profit, None, fac)
            add("dmax", "Denominator at the highest profit", b.max_denom, None, fac, "1 - {standard} - {pmax} + {var}")
            add("dmin", "Denominator at the lowest profit", b.min_denom, None, fac, "1 - {standard} - {pmin} + {var}")
            add("indicated", "Highest permitted change, own losses", i.indicated_change, f"indicated change/{c}", pct, "({lr} x (1 - {fixed}) - {ancillary}) / {dmax} - 1")
    add("z", "Credibility", i.credibility, f"credibility/{c}")
    add("complement", "Complement" if i.permitted is None else "Complement, net trend since the prior rates", i.complement, f"complement/{c}")
    if i.permitted is None:
        add("weighted", "Credibility weighted change", i.credibility_weighted_change, f"credibility weighted change/{c}", pct, "{indicated} x {z} + {complement} x (1 - {z})")
    else:
        add("weighted", "Highest permitted change", i.permitted.maximum, f"credibility weighted change/{c}", pct, "{indicated} x {z} + {complement} x (1 - {z})")
        add("lowest", "Lowest permitted change", i.permitted.minimum, f"lowest permitted change/{c}", pct, "(1 + {weighted}) x {dmax} / {dmin} - 1")
    add("filed", "Filed change", float(run[f"filed/{c}"].value), f"filed change/{c}")
    at = {k: f"({n})" for n, k in enumerate(lines, 1)}
    # one column per kind of number, so each line is printed with its own rounding
    kinds = [s for s in (pct, usd, fac) if any(x[3] == s for x in lines.values())]
    names = {pct: ("value", "Value"), usd: ("dollars", "Dollars"), fac: ("factor", "Factor")}
    notes = [f"full credibility at {float(run.choices['full credibility claims'].value):,.0f} claims; {i.claims:,.0f} claims in the experience"]
    if i.permitted is not None:
        notes.append("10 CCR 2644.2 and 2644.3; losses exclude unallocated expense, which the efficiency standard covers")
        if c in run.undecided:
            notes.append("NOT DECIDED: the highest permitted change stands in for the filed change until someone chooses")
        if c in run.not_permitted:
            notes.append("THE FILED CHANGE IS OUTSIDE THE PERMITTED RANGE")
    out = exhibit(f"Change, {c}", f"Indicated and filed change, {c}", [Column("n", "", "text"), Column("line", "Line", "text"), *(Column(names[k][0], names[k][1], *k) for k in kinds), Column("how", "Formula", "text")],
                  [{"n": at[k], "line": label, names[style][0]: v, "how": how.format(**at)} for k, (label, v, _, style, how) in lines.items()], footnotes=notes)
    return replace(out, marks=tuple(Mark(k, names[style][0], f) for k, (_, _, f, style, _) in enumerate(lines.values()) if f))


def development_exhibit(run: FilingRun, c: str) -> tuple[Exhibit, Exhibit]:
    """The triangle, and the factors measured, selected and accumulated."""
    d = run[f"development/{c}"]
    ages = d.triangle.ages
    tri = exhibit(f"Triangle, {c}", f"{d.basis.capitalize()} loss and ALAE by age in months, {c}", [Column("year", "Year", "text"), *(Column(f"a{a}", str(a), "money") for a in ages)],
                  [{"year": str(y)} | {f"a{a}": v for a, v in zip(ages, d.triangle.rows[y])} for y in d.triangle.origins])
    tri = replace(tri, marks=tuple(Mark(i, f"a{d.triangle.latest(y)[0]}", f"reported/{c}/{y}") for i, y in enumerate(d.triangle.origins)))
    cols = [Column("what", "", "text"), *(Column(f"a{a}", f"{a}-{b}" if b else f"{a}-ult", "factor", 3) for a, b in zip(ages, (*ages[1:], None)))]
    links = d.triangle.link_ratios()
    rows = [{"what": str(y)} | {f"a{a}": v for a, v in zip(ages, links[y]) if v is not None} for y in d.triangle.origins if any(v is not None for v in links[y])]
    rows += [{"what": k} | {f"a{a}": v for a, v in zip(ages, f)} for k, f in d.averages.items()]
    rows.append({"what": "selected"} | {f"a{a}": v for a, v in zip(ages, (*d.selected, d.tail))})
    rows.append({"what": "to ultimate"} | {f"a{a}": v for a, v in zip(ages, d.to_ultimate)})
    fac = exhibit(f"Development, {c}", f"Development factors, {c}", cols, rows, footnotes=[f"selected: {d.label}"])
    last = len(rows) - 1
    return tri, replace(fac, marks=(*(Mark(last, f"a{a}", f"development to ultimate/{c}/{a}") for a in ages), Mark(last - 1, f"a{ages[-1]}", f"tail/{c}")))


def ultimate_exhibit(run: FilingRun, c: str) -> Exhibit:
    rows = run[f"ultimates/{c}"]
    cols = [Column("year", "Year", "text"), Column("age", "Age"), Column("reported", "Reported", "money", adds=True), Column("factor", "To ultimate", "factor", 3),
            Column("cl", "Chain ladder", "money", adds=True), Column("bf", "Bornhuetter-Ferguson", "money"), Column("cc", "Cape Cod", "money"), Column("gb", "Benktander", "money"),
            Column("selected", "Selected", "money", adds=True)]
    return exhibit(f"Ultimates, {c}", f"Ultimate loss and ALAE, {c}", cols, [
        {"year": str(u.year), "age": u.age, "reported": u.reported, "factor": u.factor, "cl": u.chain_ladder, "bf": u.bornhuetter_ferguson, "cc": u.cape_cod, "gb": u.benktander,
         "selected": u.selected} for u in rows], total=True, facts={"reported": f"reported/{c}/{{}}", "selected": f"ultimate/{c}/{{}}"},
        footnotes=[f"selected method: {run.choices[f'ultimate method/{c}'].value}"])


def trend_exhibit(run: FilingRun, c: str) -> Exhibit:
    t = run[f"trend/{c}"]
    rows = [{"points": k, "frequency": t.frequency[k], "fr2": t.r_squared[k][0], "severity": t.severity[k], "sr2": t.r_squared[k][1], "premium": t.pure_premium[k]} for k in t.frequency]
    out = exhibit(f"Trend, {c}", f"Annual loss trend, {c}", [
        Column("points", "Fit", "text"), Column("frequency", "Frequency", "percent", 1), Column("fr2", "R-squared", "factor", 2), Column("severity", "Severity", "percent", 1),
        Column("sr2", "R-squared", "factor", 2), Column("premium", "Pure premium", "percent", 1)], [*rows, {"points": "selected", "premium": t.annual}], footnotes=[
            f"selected: {t.label}", *([f"this coverage's own data gives {t.range[0]:.1%} to {t.range[1]:.1%} a year (95% range)"] if t.range else []), *(f"weak trend: {x}" for x in t.concerns if run.growth_band(c) is None)])
    return replace(out, marks=(Mark(len(rows), "premium", f"loss trend/{c}"),))


def premium_trend_exhibit(run: FilingRun, c: str) -> Exhibit:
    t = run[f"premium trend/{c}"]
    out = exhibit(f"Premium trend, {c}", f"Annual premium trend at current rates, {c}", [Column("fit", "Fit", "text"), Column("annual", "Annual change", "percent", 1)],
                  [*({"fit": k, "annual": v} for k, v in t.options.items()), {"fit": "selected", "annual": t.annual}],
                  footnotes=[f"selected: {t.label}", *([f"the fitted trend lies between {t.range[0]:.1%} and {t.range[1]:.1%} a year (95% range)"] if t.range else []), *t.concerns])
    return replace(out, marks=(Mark(len(t.options), "annual", f"premium trend/{c}"),))


def growth_exhibit(run: FilingRun, c: str) -> Exhibit | None:
    """Every trend the state allows, and the change each would give. None where no rule limits the choice."""
    view = run[f"growth/{c}"]
    if view is None or not view.options:
        return None
    rows = [{"trend": r["trend"], "loss": r["loss"], "premium": r["premium"], "net": r["net"], "z": r["credibility"], "change": r["change"],
             "mark": ", ".join(k for k in ("recommended", "chosen") if r[k])} for r in run.growth_options(c)]
    return exhibit(f"Allowed trends, {c}", f"Trends the state allows, {c}", [
        Column("trend", "Loss trend", "text"), Column("loss", "Losses, a year", "percent", 1), Column("premium", "Premium, a year", "percent", 1), Column("net", "Net", "percent", 1),
        Column("z", "Credibility", "percent", 0), Column("change", "Highest permitted change", "percent", 1), Column("mark", "", "text")], rows,
        footnotes=["premium uses the same number of points as losses", *view.reasons])


def trend_test_exhibit(run: FilingRun, c: str) -> Exhibit:
    """How far each fitted trend can be trusted."""
    rows = [{"fit": f"{t.measure}, {t.points}", "annual": t.annual, "dw": t.durbin_watson, "years": t.years, "p": t.p_value, "low": t.low, "high": t.high} for t in run.trend_tests(c)]
    return exhibit(f"Trend tests, {c}", f"Tests of the fitted trends, {c}", [
        Column("fit", "Fit", "text"), Column("annual", "Annual change", "percent", 1), Column("dw", "Durbin-Watson", "factor", 2), Column("years", "Separate years"),
        Column("p", "p-value", "factor", 3), Column("low", "Low", "percent", 1), Column("high", "High", "percent", 1)], rows,
        footnotes=["the p-value and the 95% interval come from years that do not overlap", "a Durbin-Watson statistic well below 2 means neighboring points move together"])


def expense_exhibit(run: FilingRun, c: str) -> Exhibit:
    e = run[f"expenses/{c}"]
    return exhibit(f"Expenses, {c}", f"Expense provision, {c}", [Column("category", "Category", "text"), Column("ratio", "Ratio to premium", "percent", 1),
                   Column("fixed", "Fixed", "percent", 1, adds=True), Column("variable", "Variable", "percent", 1, adds=True)],
                   [{"category": k.replace("_", " "), "ratio": r, "fixed": f, "variable": v} for k, (r, f, v) in e.by_category.items()], total=True,
                   footnotes=[f"ULAE is {e.ulae:.1%} of loss and ALAE", "a category with no fixed or variable part is not counted in rates", *e.concerns],
                   total_facts={"fixed": f"fixed expense/{c}", "variable": f"variable expense/{c}"})


def rate_history_exhibit(run: FilingRun) -> Exhibit:
    t = run.tables["rate_changes"]
    f = (t.frame if hasattr(t, "frame") else t).sort_values("effective_date")
    rows = [{"date": d.date().isoformat(), "coverage": c if isinstance(c, str) else "all", "change": float(x)}
            for d, c, x in zip(f.effective_date, f.coverage if "coverage" in f else [None] * len(f), f.change)]
    return exhibit("Rate history", "Rate changes", [Column("date", "Effective", "text"), Column("coverage", "Coverage", "text"), Column("change", "Change", "percent", 1)], rows)


def policy_terms_exhibit(run: FilingRun) -> Exhibit | None:
    """Policy lengths and their share of premium. None when only totals are given and nobody has said."""
    if run.sources.premium == "detail":
        t = run.tables["policy_transactions"]
        mix, how = term_mix(t.frame if hasattr(t, "frame") else t).to_dict(), "from new and renewal transactions; terms under 1% are left out"
    elif run.settings.past_terms:
        mix, how = dict(run.settings.past_terms), "as the carrier gave it"
    else:
        return None
    return exhibit("Policy terms", "Policy length", [Column("months", "Months"), Column("share", "Share of premium", "percent", 1, adds=True)],
                   [{"months": int(m), "share": float(v)} for m, v in sorted(mix.items())], total=True, footnotes=[how])


def judgment_exhibit(run: FilingRun) -> Exhibit:
    """Every judgment, who made it and why. Unreviewed ones say so."""
    return exhibit("Judgments", "Judgments behind the filing", [Column("name", "Judgment", "text"), Column("value", "Value", "text"), Column("source", "Chosen by", "text"),
                   Column("why", "Reason", "text")],
                   [{"name": k, "value": c.value.label if isinstance(c.value, Pick) else str(c.value), "source": c.source, "why": c.rationale or ("" if c.reviewed else "not reviewed")}
                    for k, c in sorted(run.choices.items())])


def offbalance_exhibit(r: Rebalance) -> Exhibit:
    """How base rates were set so the new factors deliver the filed change."""
    cov = list(r.solve.target)
    now, before, goal, got = (sum(d[c] for c in cov) for d in (r.current, r.before, r.solve.target, r.solve.achieved))
    cols = [Column("coverage", "Coverage", "text"), Column("current", "Premium today", "money", formula="(1)", adds=True),
            Column("factors", "New factors, today's base rates", "money", formula="(2)", adds=True), Column("off", "Off-balance", "factor", 4, "(1) / (2)"),
            Column("target", "Target premium", "money", formula="(3)", adds=True), Column("base", "Base rate change", "factor", 4, "solved"),
            Column("achieved", "Premium at filed rates", "money", formula="(4)", adds=True), Column("change", "Change", "percent", 1, "(4) / (1) - 1")]
    return exhibit("Off-balance", "Off-balance and base rates", cols, [
        {"coverage": c, "current": r.current[c], "factors": r.before[c], "off": r.offbalance.get(c), "target": r.solve.target[c], "base": r.solve.factor[c], "achieved": r.solve.achieved[c],
         "change": r.change[c]} for c in cov], total={"off": now / before, "change": got / now - 1},
        facts={"change": "change delivered/{}"}, total_facts={"current": "in-force premium, current", "achieved": "in-force premium, proposed uncapped", "change": "overall rate impact, uncapped"},
        footnotes=["base rate changes are solved by re-rating every policy, so minimums and rounding are counted",
                   *([f"{len(r.excluded)} policies cannot be priced on both plans and are left out"] if r.excluded else [])])


def factor_exhibits(run: FilingRun, table: str) -> tuple[FactorSupport, ...]:
    """Current, indicated and selected factors with their reasons, one exhibit per coverage in the table."""
    study = next(s for s in run.studies if s.table == table)
    chosen, choice = run[f"factors/{table}"], run.choices[f"factors/{table}"]
    ev, values = chosen.evidence, chosen.values
    at = next((i for i, k in enumerate(chosen.table.keys) if k.name == "coverage"), None)
    out = []
    for seg, held in ev.base.items():
        rows = [r for r in ev.rows if at is None or r.cells[at] == seg]
        spoken = [r for r in rows if r.indicated is not None]
        if not spoken:
            continue
        why = choice.rationale or ("credibility weighted with the current factor" if chosen.label == "credibility weighted" else "")
        by_hand = {c for c, *_ in choice.value.by_hand} if isinstance(choice.value, Selected) else set()
        reasons = {r.cells: why for r in spoken if why and r.cells not in by_hand} | {r.cells: "no evidence, current factor kept" for r in rows if r.indicated is None} | dict(chosen.reasons)
        f = factor_support(table if at is None else f"{table}, {seg}", {r.cells: r.current for r in rows}, {r.cells: r.current if r.indicated is None else r.indicated for r in rows},
                           {r.cells: values[r.cells] for r in rows}, threshold=study.threshold, reasons={k: v for k, v in reasons.items() if k in {r.cells for r in rows}}, table=table,
                           exposure=None if all(r.exposure is None for r in rows) else {r.cells: r.exposure for r in rows},
                           interval=None if all(r.low is None for r in rows) else {r.cells: (r.low, r.high) for r in rows},
                           credibility=None if all(r.credibility is None for r in rows) else {r.cells: r.credibility for r in rows})
        notes = (f"indicated: {ev.source}, with {' / '.join(map(str, held))} held at its current factor", f"selected: {choice.value}, by {choice.source}", *ev.notes)
        marks = f.exhibit.marks
        if table not in {t.name for t in run.current_plan.tables}:
            marks = tuple(m for m in marks if not m.fact.startswith("current rate/"))
            notes += ("this table is new: the current column is its starting factor in the new plan",)
        out.append(replace(f, exhibit=replace(f.exhibit, marks=marks, footnotes=(*f.exhibit.footnotes, *notes))))
    return tuple(out)


# ---- the whole package -----------------------------------------------------------

@dataclass(frozen=True)
class Package:
    run_id: str
    exhibits: tuple[Exhibit, ...]
    manual: RateManual | None
    impact: Impact | None
    samples: tuple[SampleRisk, ...]
    facts: Mapping[str, Any]
    proposed_plan: Any
    built: Mapping[str, Exhibit]  # every document as the run made it, to catch later edits
    final: bool = False  # set only by ``final.final_package``; anything else is a draft

    def exhibit(self, id: str) -> Exhibit:
        return next(e for e in self.documents if e.id == id)

    @property
    def documents(self) -> tuple[Exhibit, ...]:
        return (*self.exhibits, *(s.worksheet for s in self.samples), *((p.page for p in self.manual.pages) if self.manual else ()))

    def with_exhibit(self, e: Exhibit) -> "Package":
        """Replace a document by an edited one. What comes back is a draft again."""
        out = replace(self, final=False, exhibits=tuple(e if x.id == e.id else x for x in self.exhibits),
                      samples=tuple(replace(s, worksheet=e) if s.worksheet.id == e.id else s for s in self.samples))
        if self.manual is not None:
            out = replace(out, manual=replace(self.manual, pages=tuple(replace(p, page=e) if p.page.id == e.id else p for p in self.manual.pages)))
        return out

    def check(self, *others: Doc) -> ConsistencyReport:
        """Compare every document with every other, with the run, and with ``others``."""
        r = check_consistency([*self.documents, *others], self.facts)
        r = replace(r, mismatches=(*r.mismatches, *(m for d in self.documents for m in _edits(self.built[d.id], d))))
        if self.manual is None:
            return r
        extra = check_pages(self.proposed_plan, self.manual)
        if not extra:  # with every rate printed right, the samples must come out the same from the pages
            extra = check_samples(self.samples, self.impact, plan_from_pages(self.proposed_plan, self.manual))  # type: ignore[arg-type]
        return replace(r, mismatches=(*r.mismatches, *extra))


def _edits(built: Exhibit, now: Exhibit) -> list[Mismatch]:
    """Cells that no longer show what the run produced."""
    if now is built:
        return []
    a, b = built.table(), now.table()
    if len(a) != len(b) or a[0] != b[0]:
        return [Mismatch("against the run", now.id, f"the document has {len(b) - 1} rows and {len(b[0])} columns", f"the run made {len(a) - 1} and {len(a[0])}")]
    return [Mismatch("against the run", f"{now.id}, {x[0]}, {h}", f"the document shows {v or 'nothing'}", f"the run gives {u or 'nothing'}")
            for x, y in zip(a[1:], b[1:]) for h, u, v in zip(a[0], x, y) if u != v]


def package(run: FilingRun, *, samples: int = 10, describe: Sequence[str] = (), maximum_increase: float | None = None, maximum_decrease: float | None = None) -> Package:
    """Everything a filing shows, from one run."""
    run.complete()
    known = facts(run)
    out = [summary_exhibit(run), rate_history_exhibit(run)]
    terms = policy_terms_exhibit(run)
    if terms is not None:
        out.append(terms)
    for c in run.settings.coverages:
        out += [indication_exhibit(run, c), change_exhibit(run, c), *development_exhibit(run, c), ultimate_exhibit(run, c), trend_exhibit(run, c), trend_test_exhibit(run, c), premium_trend_exhibit(run, c)]
        allowed = growth_exhibit(run, c)
        out += [*([allowed] if allowed is not None else []), *([expense_exhibit(run, c)] if run.sources.expenses else [])]
    for s in run.studies:
        out += [f.exhibit for f in factor_exhibits(run, s.table)]
    out.append(judgment_exhibit(run))
    for s in run.studies:
        known |= {rate_fact(s.table, cells): v for cells, v in run[f"factors/{s.table}"].table.rows}
        known |= {"current " + rate_fact(t.name, cells): v for t in run.current_plan.tables if t.name == s.table for cells, v in t.rows}
    ca = run.settings.method == "california"
    if not ca:
        out += [e for c in run.settings.coverages for e in premium_trend_exhibits(run, c)]
    if "proposed plan" not in run.graph.steps:
        out += state_exhibits(run) if ca else ()
        return _finish(Package(run.id, tuple(out), None, None, (), known, None, {}))
    current, proposed = run.current_plan, run["proposed plan"][0]
    new = run.starting_plan
    for t in run.changed_tables:
        new = new.with_table(t)
    r = rebalance(current, new, run.book, {c: run[f"filed rate/{c}"] for c in run.settings.coverages if c in current.coverages})
    if r.solve.plan != proposed:
        raise ValueError("the base rates do not solve to the run's proposed plan")
    impact = policy_impact(current, proposed, run.book, maximum_increase=maximum_increase, maximum_decrease=maximum_decrease)
    worked = sample_risks(impact, count=samples, show=describe)
    manual = rate_manual(current, proposed)
    out += [offbalance_exhibit(r), dislocation_exhibit(impact)]
    if maximum_increase is not None or maximum_decrease is not None:
        out.append(dislocation_exhibit(impact, capped=True))
    out += [driver_exhibit(impact), sample_summary(worked)]
    out += state_exhibits(run, r, impact, proposed) if ca else ()
    a, b, k = (float(x.sum()) for x in (impact.current, impact.proposed, impact.capped))
    known |= {"policies in force": len(impact.rows), "in-force premium, current": a, "in-force premium, proposed uncapped": b, "in-force premium, proposed capped": k,
              "overall rate impact, uncapped": b / a - 1, "overall rate impact, capped": k / a - 1}
    known |= {f"change delivered/{c}": v for c, v in r.change.items()}
    known |= {rate_fact(t.name, cells): v for t in proposed.tables for cells, v in t.rows} | {"current " + rate_fact(t.name, cells): v for t in current.tables for cells, v in t.rows}
    for i, s in enumerate(worked, 1):
        known[f"sample premium {i}, current"] = rate(current, run.book.policy(current, s.row)).premium
        known[f"sample premium {i}, proposed"] = rate(proposed, run.book.policy(proposed, s.row)).premium
    return _finish(Package(run.id, tuple(out), manual, impact, worked, known, proposed, {}))


def _finish(p: Package) -> Package:
    return replace(p, built={d.id: d for d in p.documents})
