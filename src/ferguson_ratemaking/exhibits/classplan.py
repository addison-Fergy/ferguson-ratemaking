"""The class plan exhibits the engine works out: 4 sequential analysis, 5 bands, 6 relativities, 7 factor weights and 8 revenue."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from ..california import good_driver_relativities
from ..classplan import FREQUENCY, MANDATORY, METHODS, Banding, ClassPlan, Separated, Weights, weighing
from .sheet import Column, Exhibit, Live, Mark, exhibit

_say = lambda s: s[:1].upper() + s[1:]  # a factor or a rating factor as a heading


def sequential_exhibit(plan: ClassPlan, coverage: str, method: str = "loss residual", names: Mapping[str, str] | None = None) -> Exhibit:
    """Every pass of one coverage, in the layout the instructions show for ``method``. Both methods reach the same relativities."""
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}'; the Department recognizes {' and '.join(METHODS)}")
    residual = method == "loss residual"
    cols = [Column("pass", "Pass", "text"), Column("category", "Category", "text"), Column("exposure", "Exposures", "number", 1, "(1)"), Column("claims", "Claims", "number", 0, "(2)")]
    if residual:
        cols += [Column("actual", "Average loss", "money", 2, "(3)"), Column("expected", "Average PPBOPF", "money", 2, "(4)"), Column("residual", "Loss residual", "money", 2, "(3) - (4)"), Column("indicated", "Indicated relativity", "factor", 4, "(3) / (4)")]
    else:
        cols += [Column("actual", "Unadjusted loss relativity", "factor", 4, "(3)"), Column("expected", "Average PRFPF, balanced", "factor", 4, "(4)"), Column("indicated", "Adjusted relativity", "factor", 4, "(3) / (4)")]
    n = 7 if residual else 6
    cols += [Column("credibility", "Credibility", "factor", 3, f"({n})"), Column("complement", "Complement of credibility", "factor", 4, f"({n + 1})"),
             Column("weighted", "Credibility weighted relativity", "factor", 4, f"({n}) x ({n - 1}) + (1 - ({n})) x ({n + 1})"), Column("selected", "Selected factor", "factor", plan.decimals, f"({n + 3})"),
             Column("balanced", "Balanced relativity", "factor", 4, f"({n + 4})")]
    rows, live = [], []
    for p in plan.initial[coverage]:
        first = len(rows)
        rate = p.kind == FREQUENCY and residual
        for i, x in enumerate(p.levels):
            seen = x.exposure > 0
            actual = (x.indicated * p.expected(x) if residual else p.loss_relativity(x)) if seen else None
            expected = (p.expected(x) if residual else x.prior / p.average_prior) if seen else None
            row = {"pass": f"{p.number}. {_say(p.factor)}" if i == 0 else "", "category": x.category, "exposure": x.exposure, "claims": x.claims, "actual": actual, "expected": expected,
                   "indicated": x.indicated if seen else None, "credibility": x.credibility, "complement": x.complement, "weighted": x.weighted, "selected": x.selected, "balanced": x.balanced}
            rows.append(row | ({"residual": None if actual is None else actual - expected} if residual else {}))
            live.append(Live(first + i, "balanced", f"{{selected@{first + i}}} / {{selected@{first + len(p.levels)}}}"))
        last = first + len(p.levels) - 1
        average = {"pass": "", "category": "Average", "exposure": p.exposure, "claims": sum(x.claims for x in p.levels), "actual": p.average_loss if residual else 1.0, "expected": p.average_loss if residual else 1.0,
                   "indicated": 1.0, "complement": 1.0, "weighted": p.average("weighted"), "selected": p.average("selected"), "balanced": 1.0}
        rows.append(average | ({"residual": 0.0} if residual else {}))
        live += [Live(last + 1, k, f"SUM({{{k}@{first}:{last}}})") for k in ("exposure", "claims")]
        live += [Live(last + 1, k, f"SUMPRODUCT({{{k}@{first}:{last}}}, {{exposure@{first}:{last}}}) / {{exposure@{last + 1}}}") for k in ("complement", "weighted", "selected", "balanced")]
        if rate:  # claims, not losses, for the frequency bands: shown for every 100 exposures so that the column can be read
            for r in rows[first:]:
                for k in ("actual", "expected", "residual"):
                    r[k] = None if r[k] is None else 100 * r[k]
    notes = [
        f"method: {method}; {'PPBOPF is the pure premium based on prior factors' if residual else 'PRFPF is the prior relativities from prior factors'}",
        f"credibility: the square root of claims over {plan.full_credibility:,.0f}, at most 1; its complement is the current relativity, balanced to 1.00",
        "balanced relativity: the selected factor over its average, so that each factor averages 1.00",
    ]
    if any(p.kind == FREQUENCY for p in plan.initial[coverage]):
        notes.append(f"the {FREQUENCY} pass compares claims{' for every 100 exposures' if residual else ''} instead of losses; the severity pass that follows explains the size of claims")
    notes += [f"{_say(p.factor)}: some factors were set by hand: {p.by_hand}" for p in plan.initial[coverage] if p.by_hand]
    thin = [t for t in plan.thin if t[0] == coverage]
    if thin:
        notes.append("few claims behind a large move: " + "; ".join(f"{f} {k} ({n:,.0f} claims, {v:+.0%})" for _, f, k, n, v in thin))
    if plan.correction:
        notes.append("the corrections made to put the factor weights in order are in Exhibit 7")
    return exhibit(f"Class plan exhibit 4, {coverage}", f"Exhibit 4: sequential analysis, {(names or {}).get(coverage, coverage)}", cols, rows, footnotes=notes, live=live)


def bands_exhibits(plan: ClassPlan, names: Mapping[str, str] | None = None) -> tuple[Exhibit, ...]:
    """Exhibit 5: how each ZIP code got its band, the bands themselves, and the ZIP codes that move."""
    say, out = (names or {}), []
    for b in plan.bandings:
        what = "Frequency" if b.kind == FREQUENCY else "Severity"
        out.append(exhibit(f"Class plan exhibit 5, {what.lower()} ZIP codes", f"Exhibit 5: {what.lower()} band of each ZIP code", [
            Column("zip", "ZIP code", "text"), Column("exposure", "Exposures", "number", 1, "(1)", adds=True), Column("claims", "Claims", "number", 0, "(2)", adds=True), Column("indicated", "Indicated relativity", "factor", 4, "(3)"),
            Column("credibility", "Credibility", "factor", 3, "(4)"), Column("complement", "Complement", "factor", 4, "(5)"), Column("index", "Index", "factor", 4, "(4) x (3) + (1 - (4)) x (5)"),
            Column("now", "Current band", "text"), Column("band", "Proposed band", "text")],
            [{"zip": r.zip, "exposure": r.exposure, "claims": r.claims, "indicated": r.indicated, "credibility": r.credibility, "complement": r.complement, "index": r.index, "now": r.now, "band": r.band} for r in b.rows], total=True, footnotes=_how(b)))
        rates = {c: next(p for p in plan.passes[c] if p.factor == b.factor) for c in plan.coverages if any(p.factor == b.factor for p in plan.passes[c])}
        rows = []
        for band in sorted(set(b.assignment.values()), key=int):
            mine = [r for r in b.rows if r.band == band]
            rows.append({"band": band, "zips": len(mine), "exposure": sum(r.exposure for r in mine), "low": min(r.index for r in mine), "high": max(r.index for r in mine)}
                        | {f"f {c}": next(x.selected for x in p.levels if x.category == band) for c, p in rates.items()})
        out.append(exhibit(f"Class plan exhibit 5, {what.lower()} bands", f"Exhibit 5: {what.lower()} bands and their factors", [
            Column("band", "Band", "text"), Column("zips", "ZIP codes", "number", 0, "(1)", adds=True), Column("exposure", "Exposures", "number", 1, "(2)", adds=True), Column("low", "Lowest index", "factor", 4, "(3)"), Column("high", "Highest index", "factor", 4, "(4)"),
            *(Column(f"f {c}", f"{say.get(c, c)} factor", "factor", plan.decimals, f"({i})") for i, c in enumerate(rates, 5))], rows, total=True,
            footnotes=[f"the bands keep {b.explained:.0%} of the spread between ZIP codes", f"California allows up to 20 {what.lower()} bands"]))
        if b.moved:
            out.append(exhibit(f"Class plan exhibit 5, {what.lower()} moves", f"Exhibit 5: ZIP codes that change {what.lower()} band", [
                Column("zip", "ZIP code", "text"), Column("now", "Current band", "text"), Column("band", "Proposed band", "text"), Column("exposure", "Exposures", "number", 1, "(1)", adds=True),
                Column("claims", "Claims", "number", 0, "(2)", adds=True), Column("index", "Index", "factor", 4, "(3)")],
                [{"zip": r.zip, "now": r.now, "band": r.band, "exposure": r.exposure, "claims": r.claims, "index": r.index} for r in b.moved], total=True,
                footnotes=["band numbers run from the lowest index to the highest, so the same number does not mean the same band before and after"]))
    return tuple(out)


def _how(b: Banding) -> list[str]:
    frequency = b.kind == FREQUENCY
    full = b.rule.full_frequency if frequency else b.rule.full_severity
    return [
        "all coverages together, each on its own average first",
        "indicated: claims over the claims expected from the exposures and every other rating factor" if frequency else "indicated: losses over the claims times the coverage's average claim",
        f"credibility: the square root of claims over {full:,.0f}, at most 1",
        f"complement: {b.rule.complement_source or 'what the current band shows, itself credibility weighted with the average'}",
        *([f"set by hand: ZIP codes {', '.join(b.rule.by_hand[b.kind])}. {b.rule.reason}"] if b.rule.by_hand.get(b.kind) else []),
        f"proposed band: the grouping into {b.rule.count} runs of neighboring indexes that leaves the least spread, weighted by exposure, inside the bands",
    ]


def relativities_exhibit(plan: ClassPlan, factor: str, names: Mapping[str, str] | None = None) -> Exhibit:
    """Exhibit 6: one factor's current and proposed relativities for every coverage."""
    say = names or {}
    passes = {c: p for c in plan.coverages for p in plan.passes[c] if p.factor == factor}
    if not passes:
        raise KeyError(f"the class plan has no factor '{factor}'")
    kinds = next(iter(passes.values())).kind
    new = any(b.factor == factor for b in plan.bandings)
    cats = list(dict.fromkeys(x.category for p in passes.values() for x in p.levels))
    at = {c: {x.category: x for x in p.levels} for c, p in passes.items()}
    cols, n = [Column("category", "Category", "text")], 1
    for c in passes:
        cols += [Column(f"now {c}", f"{say.get(c, c)}, {'average of the current bands' if new else 'current'}", "factor", plan.decimals, f"({n})"), Column(f"new {c}", f"{say.get(c, c)}, proposed", "factor", plan.decimals, f"({n + 1})"),
                 Column(f"change {c}", f"{say.get(c, c)}, change", "percent", 1, f"({n + 1}) / ({n}) - 1")]
        n += 3
    rows = []
    for k in cats:
        r: dict = {"category": k}
        for c in passes:
            x = at[c].get(k)
            if x:
                r |= {f"now {c}": x.current, f"new {c}": x.selected, f"change {c}": x.selected / x.current - 1}
        rows.append(r)
    return exhibit(f"Class plan exhibit 6, {factor}", f"Exhibit 6: {factor} relativities", cols, rows, footnotes=[f"rating factor under the regulations: {kinds}", "proposed: the selected factors of Exhibit 4" + (", after the corrections in Exhibit 7" if any(p.correction != 1 for p in passes.values()) else "")])


def weight_exhibits(plan: ClassPlan, names: Mapping[str, str] | None = None, source: str = "the same data used to perform the sequential analysis", exposures: Mapping | None = None, changes: Mapping[str, float] | None = None) -> tuple[Exhibit, ...]:
    """Exhibit 7: the summary for each coverage, as page CP-8 asks, then the calculation in the columns of the state's template."""
    say, out = names or {}, []
    for w in plan.weights:
        out.append(_summary(plan, w, say, source))
    out += [_separation(s, say, plan) for s in plan.separated]
    for c in plan.coverages:
        moved = any(p.correction != 1 for p in plan.passes[c])
        out.append(_calculation(plan, c, say, exposures or {}, (changes or {}).get(c, 0.0), corrected=moved))
        if moved:  # the template's instructions ask for both
            out.append(_calculation(plan, c, say, exposures or {}, (changes or {}).get(c, 0.0), corrected=False, before=True))
    return tuple(out)


def _summary(plan: ClassPlan, w: Weights, say: Mapping[str, str], source: str) -> Exhibit:
    rows = []
    good = [{"factor": "Good driver discount", "kind": _say(MANDATORY[0]), "initial": w.good_driver, "final": w.good_driver}] if w.good_driver else []
    for i, k in enumerate(MANDATORY):
        mine = [r for r in w.rows if r.kind == k]
        rows += [{"factor": _say(r.factor), "kind": _say(k), "initial": r.initial, "correction": r.correction if r.correction != 1 else None, "final": r.final} for r in mine] + (good if i == 0 else [])
        rows.append({"factor": f"{_say(k)}, total", "kind": "Mandatory factor", "initial": w.mandatory("initial")[i], "final": w.mandatory()[i], "place": str(i + 1)})
    limit = w.mandatory()[2]
    for r in w.rows:
        if r.kind not in MANDATORY:
            rows.append({"factor": _say(r.factor), "kind": _say(r.kind), "initial": r.initial, "correction": r.correction if r.correction != 1 else None, "final": r.final, "place": "below the third" if r.final < limit else "too large"})
    notes = [f"exposures: {source}", "required order: driving safety record, annual mileage, years of driving experience, then every optional factor"]
    notes += [f"out of order: {v}" for v in w.violations()] or ["the final weights are in the required order"]
    if plan.correction:
        notes.append(f"correction: each category's distance from 1.00 is multiplied by the factor shown ({'tempering, below 1' if plan.correction == 'temper' else 'pumping, above 1'}), which moves the weight in proportion")
    elif w.violations():
        notes.append("no correction has been chosen yet")
    notes += [f"the {k} factors pass one by one but together would outweigh the years of driving experience" for k in w.close]
    if len(w.parts) > 1:
        notes.append(f"the weights of {' and '.join(say.get(c, c) for c in w.parts)} are added, each at its average rate with the proposed change")
    title = " and ".join(say.get(c, c) for c in w.parts)
    totals = [i for i, r in enumerate(rows) if r.get("place") in ("1", "2", "3")]
    e = exhibit(f"Class plan exhibit 7, {w.coverage}", f"Exhibit 7: factor weights, {title}", [
        Column("factor", "Factor", "text"), Column("kind", "Rating factor", "text"), Column("initial", "Initial weight", "number", 2, "(1)"), Column("correction", "Correction factor", "factor", 4, "(2)"),
        Column("final", "Final weight", "number", 2, "(3)"), Column("place", "Order", "text")], rows, footnotes=notes)
    return replace(e, marks=tuple(Mark(i, "final", f"weight {n}/{w.coverage}") for n, i in enumerate(totals, 1)))


def _calculation(plan: ClassPlan, c: str, say: Mapping[str, str], other: Mapping, change: float, *, corrected: bool, before: bool = False) -> Exhibit:
    b, rows, live = plan.average_rates[c] * (1 + change), [], []

    def block(name: str, cats: Sequence[str], exposure: Sequence[float], relativity: Sequence[float]) -> None:
        first, total = len(rows), sum(exposure)
        end = first + len(cats)
        average = sum(r * e for r, e in zip(relativity, exposure)) / total
        for i, (k, e, r) in enumerate(zip(cats, exposure, relativity)):
            share, bal = e / total, r / average
            rows.append({"factor": name if i == 0 else "", "category": k, "exposure": e, "relativity": r, "share": share, "balanced": bal, "distance": abs(bal - 1), "product": abs(bal - 1) * share, "weight": abs(bal - 1) * share * b})
            at = first + i
            live.extend([Live(at, "share", f"{{exposure@{at}}} / {{exposure@{end}}}"), Live(at, "balanced", f"{{relativity@{at}}} / {{relativity@{end}}}"), Live(at, "distance", f"ABS({{balanced@{at}}} - 1)")])
        rows.append({"factor": "", "category": "Total", "exposure": total, "relativity": average, "share": 1.0, "balanced": 1.0, "product": sum(r["product"] for r in rows[first:]), "weight": sum(r["weight"] for r in rows[first:])})
        live.extend(Live(end, k, f"SUM({{{k}@{first}:{end - 1}}})") for k in ("exposure", "share", "product", "weight"))
        live.append(Live(end, "relativity", f"SUMPRODUCT({{relativity@{first}:{end - 1}}}, {{exposure@{first}:{end - 1}}}) / {{exposure@{end}}}"))

    apart = {f for s in plan.separated if s.coverage == c for f in s.factors}
    for p in (plan.initial if before else plan.passes)[c]:
        if p.factor in apart:
            continue
        block(_say(p.factor), [x.category for x in p.levels], weighing(p, other), [x.selected for x in p.levels])
    if plan.good_driver_share is not None:
        s = plan.good_driver_share
        block("Good driver discount", ["Not a good driver", "Good driver"], [1 - s, s], good_driver_relativities(s))
    which = " before correction" if before else " after correction" if corrected else ""
    notes = [f"the weights of {', '.join(sorted(apart))} are worked out in the exhibit that separates them"] if apart else []
    return exhibit(f"Class plan exhibit 7 calculation{' before correction' if before else ''}, {c}", f"Exhibit 7: factor weight calculation{which}, {say.get(c, c)}", [
        Column("factor", "Factor", "text"), Column("category", "Category (i)", "text"), Column("exposure", "Exposure", "number", 2, "(1)"), Column("relativity", "Proposed relativity", "factor", 4, "(2)"), Column("share", "% of exposure, Ei", "percent", 2, "(3)"),
        Column("balanced", "Balanced relativity, Ri", "factor", 4, "(4)"), Column("distance", "|Ri - R|", "factor", 4, "(5)"), Column("product", "|Ri - R| x Ei", "factor", 5, "(3) x (5)"), Column("weight", "|Ri - R| x Ei x B", "number", 3, "(6) x B")],
        rows, live=live, footnotes=[f"B, the average rate: ${b:,.2f}, the latest trended premium at current rates for one exposure{f' with the proposed change of {change:+.1%}' if change else ''}", "R: 1.00, because the factors multiply", "the columns are those of the Department's Factor Weight Calculation template", *notes])


def _separation(s: Separated, say: Mapping[str, str], plan: ClassPlan) -> Exhibit:
    first, *rest = s.factors
    cols = [*(Column(f"k{i}", _say(f), "text") for i, f in enumerate(s.factors)), Column("exposure", "Exposure", "number", 2, "(1)"), Column("combined", "Combined relativity", "factor", 4, "(2)")]
    cols += [Column(f"r{i}", f"{_say(f)}, own relativity", "factor", 4, f"({i + 3})") for i, f in enumerate(s.factors)]
    rows = [{**{f"k{i}": r[f] for i, f in enumerate(s.factors)}, "exposure": r["exposure"], "combined": r["combined"], **{f"r{i}": s.average[f][n] for i, f in enumerate(s.factors)}} for n, r in enumerate(s.rows)]
    total = {"exposure": sum(r["exposure"] for r in rows), **{f"r{i}": s.distance[f] for i, f in enumerate(s.factors)}}
    return exhibit(f"Class plan exhibit 7 separation, {s.coverage}", f"Exhibit 7: factors rated together with {first}, {say.get(s.coverage, s.coverage)}", cols, rows, total={"k0": "Average distance from 1.00", **total}, footnotes=[
        "follows the Department's Combined Mandatory-Optional Factor Weights template",
        f"{first}: the combined relativities, balanced to 1.00, averaged over each of its categories",
        *(f"{f}: what is left after dividing by the relativities before it, averaged within each category of {first}" for f in rest),
        f"each weight in the summary is the average distance times the average rate{', after correction' if plan.correction else ''}"])


def revenue_exhibit(plan: ClassPlan, names: Mapping[str, str] | None = None) -> Exhibit:
    """Exhibit 8: the base rate offset that keeps the new factors from changing the premium."""
    say = names or {}
    rows = [{"coverage": say.get(c, c), "now": plan.combined[c][0], "new": plan.combined[c][1], "effect": plan.combined[c][1] / plan.combined[c][0] - 1, "offset": plan.offset(c)} for c in plan.coverages]
    marks = tuple(Mark(i, k, f"{f}/{c}") for i, c in enumerate(plan.coverages) for k, f in (("effect", "premium effect"), ("offset", "offset")))
    e = exhibit("Class plan exhibit 8", "Exhibit 8: effect of the new factors on premium, and the offset", [
        Column("coverage", "Coverage", "text"), Column("now", "Average combined relativity, current", "factor", 4, "(1)"), Column("new", "Average combined relativity, proposed", "factor", 4, "(2)"),
        Column("effect", "Effect before the offset", "percent", 1, "(2) / (1) - 1"), Column("offset", "Base rate offset", "factor", 4, "(1) / (2)")], rows,
        footnotes=["every rating factor of the analysis multiplied together for each vehicle, then averaged over the exposures", "factors outside the analysis, such as limits, deductibles and the good driver discount, are taken as unrelated to the change; pricing every policy again shows the exact effect"])
    return replace(e, marks=marks)


def class_plan_exhibits(plan: ClassPlan, *, method: str = "loss residual", names: Mapping[str, str] | None = None, weight_source: str = "the same data used to perform the sequential analysis", weight_exposures: Mapping | None = None, changes: Mapping[str, float] | None = None) -> tuple[Exhibit, ...]:
    """Exhibits 4 to 8, in order."""
    return (*(sequential_exhibit(plan, c, method, names) for c in plan.coverages), *bands_exhibits(plan, names),
            *(relativities_exhibit(plan, f.name, names) for f in plan.factors), *weight_exhibits(plan, names, weight_source, weight_exposures, changes), revenue_exhibit(plan, names))


__all__ = ["bands_exhibits", "class_plan_exhibits", "relativities_exhibit", "revenue_exhibit", "sequential_exhibit", "weight_exhibits"]
