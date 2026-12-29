"""The indication steps: expenses, loads, profit, the indication by coverage and the filed change."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import pandas as pd

from ..credibility import credibility_weighted, square_root_credibility
from ..california import trend_period, years_needed
from ..data.aggregate import premium_by_period, year_lag, year_of, year_start
from ..data import summary as totals
from ..indication import ExperienceYear, loss_ratio_indicated_change, loss_ratio_indication
from ..timeutil import year_fraction
from ..trend import average_accident_date_future, average_written_date_future, trend_factor
from .choices import UNDECIDED, Decided, decide
from .methods import california, pure_premium
from .results import CoverageIndication, Expenses
from .settings import DETAIL, USUAL_YEARS, ExpenseRule, Sources
from .growth import is_quarterly
from .steps_experience import _for, _past_terms, term_mix


def _total_premium(g: Mapping[str, Any], sources: Sources, begins: int = 1) -> pd.DataFrame:
    """Every coverage together, by year."""
    if sources.premium == "totals":
        return totals.premium_years(g["premium_summary"], g["settings.valuation"], begins)
    return (
        premium_by_period(g["policy_transactions"], g["settings.valuation"], by=(), year_begins=begins)
        .assign(year=lambda d: year_of(d.period_start, begins))
        .set_index("year")
    )


def _fees(c: str, sources: Sources):
    """Fees that count as premium, by year. A fee on the whole policy is shared by earned premium."""

    def step(g: Mapping[str, Any]) -> dict[int, float]:
        begins, f = g["settings.year_begins"], g["fees"]
        f = f[f.period_start <= pd.Timestamp(g["settings.valuation"])]
        named = f.coverage.notna() if "coverage" in f else pd.Series(False, index=f.index)
        by_year = lambda x: x.amount.groupby(year_of(x.period_start, begins)).sum()
        mine, shared = by_year(f[named & (f.coverage == c)] if named.any() else f.iloc[:0]), by_year(f[~named])
        prem, everyone = g[f"premium/{c}"].earned_premium, None
        out = {}
        for y in prem.index:
            out[int(y)] = float(mine.get(y, 0.0))
            if y in shared.index and prem[y]:
                everyone = _total_premium(g, sources, begins).earned_premium if everyone is None else everyone
                out[int(y)] += float(shared[y] * prem[y] / everyone[y])
        return {y: x for y, x in out.items() if y in set(mine.index) | set(shared.index)}

    return step


def _calendar_premium(g: Mapping[str, Any], sources: Sources, c: str | None) -> pd.DataFrame:
    """Premium by calendar year, to set beside calendar year expenses, when the run's own years start in another month."""
    cut = pd.Timestamp(g["settings.valuation"])
    if sources.premium == "detail":
        t = g["policy_transactions"]
        f = premium_by_period(t if c is None else _for(t, c), cut, by=()).assign(year=lambda d: d.period_start.dt.year).set_index("year", drop=False)
        begun = t.booked_date.min()
    else:
        s = g["premium_summary"]
        s = s if c is None else totals.one_coverage(s, c, "premium summary")
        if not is_quarterly(s):
            raise ValueError("expenses are by calendar year and the premium years start in another month: send premium by quarter")
        f, begun = totals.premium_years(s, cut), s.period_start.min()
    whole = [y for y in f.index if (y < cut.year or (cut.month, cut.day) == (12, 31)) and pd.Timestamp(int(y), 1, 1) >= begun.normalize().replace(day=1)]
    return f.loc[whole]


def _paid(g: Mapping[str, Any], sources: Sources, c: str | None, years: Sequence[int]) -> float:
    """Loss and ALAE paid in the calendar years, by coverage or in all."""
    if sources.losses == "totals":
        s, begins = g["loss_summary"], g["settings.year_begins"]
        if begins != 1:
            raise ValueError("ULAE is by calendar year and the triangles are not, so payments cannot be matched; send claim detail, or leave ULAE out")
        grew = totals.calendar_paid(
            totals.losses(
                s if c is None else totals.one_coverage(s, c, "loss summary"),
                g["settings.valuation"],
                g["settings.loss_cap"],
            ),
            g["settings.valuation"],
        )
        gone = [str(y) for y in years if y not in grew.index]
        if gone:
            raise ValueError(
                f"payments in {', '.join(gone)} cannot be read from the triangles, and ULAE is measured against them"
            )
        return float(grew[list(years)].sum())
    t = g["claim_transactions"]
    if c is not None:
        cl = g["claims"]
        t = t[t.claim_id.isin(cl.claim_id[cl.coverage == c])]
    return float((t.paid_loss + t.paid_alae)[t.transaction_date.dt.year.isin(years)].sum())


def _expenses(c: str, sources: Sources = DETAIL):
    def step(g: Mapping[str, Any]) -> Expenses:
        if not sources.expenses:
            return Expenses(0.0, 0.0, {}, 0.0)  # the California formula has the state's standard instead
        everything, rules = g["expenses"], g["settings.expense_rules"]
        fiscal = g["settings.year_begins"] != 1
        prem = _calendar_premium(g, sources, c) if fiscal else g[f"premium/{c}"]
        by_cov = "coverage" in everything and everything.coverage.notna().any()
        e = _for(everything, c) if by_cov else everything
        years = sorted(set(e.calendar_year.astype(int)) & set(prem.index))[-3:]
        if not years:
            raise ValueError("no expense year matches a premium year")
        company = _calendar_premium(g, sources, None) if fiscal else _total_premium(g, sources)
        base = prem if by_cov else company
        denominators = {k: base[f"{k}_premium"] for k in ("written", "earned") if f"{k}_premium" in base}
        table = e[e.calendar_year.isin(years)].groupby("category").amount.sum()
        shared = [k for k, r in (rules or {}).items() if r.spread == "exposure" and k in set(everything.category)]
        table = table.reindex(table.index.union(shared), fill_value=0.0)  # shared by every coverage, listed for it or not
        ulae_name = g["settings.ulae_category"]
        parts, fixed, variable = {}, 0.0, 0.0
        each = {y: 0.0 for y in years}  # fixed dollars this coverage carries, by year
        concerns = []
        for cat, amount in table.items():
            if cat == ulae_name:
                continue
            rule = (rules or {}).get(cat) if rules is not None else ExpenseRule()
            if rule is None:
                raise ValueError(f"there is no rule for the expense category '{cat}'")
            if rule.basis not in denominators:
                raise ValueError(
                    f"'{cat}' is measured against {rule.basis} premium, which the premium summary does not have"
                )
            below = denominators[rule.basis]
            ratio = float(amount / below.loc[years].sum())
            if not rule.include:
                parts[cat] = (ratio, 0.0, 0.0)
                continue
            if rule.spread == "exposure":
                f, v, spent = _by_exposure(everything[everything.category == cat], rule, prem, company, years, cat)
            else:
                own = rule.share(c)
                f, v = ratio * own, ratio * (1 - own)
                amounts = e[e.category == cat].groupby("calendar_year").amount.sum()
                spent = {
                    y: float(amounts.get(y, 0.0)) * own
                    * (1.0 if by_cov else float(prem[f"{rule.basis}_premium"][y] / below[y]))
                    for y in years
                }
                if by_cov and not isinstance(rule.fixed, Mapping):
                    whole = everything[(everything.category == cat) & everything.calendar_year.isin(years)].amount.sum()
                    usual = float(whole / company[f"{rule.basis}_premium"].loc[years].sum())
                    # a cost that follows premium has one ratio; a cost per car has a large one where premium is small
                    if ratio > 2 * usual and ratio - usual > 0.05:
                        concerns.append(
                            f"{str(cat).replace('_', ' ')} is {ratio:.0%} of {c} premium and {usual:.0%} of all premium, so it is not spread "
                            f"by premium; one fixed share for every coverage splits it wrongly. Give {c} its own fixed share, or spread by exposure"
                        )
            parts[cat] = (f + v, f, v)
            for y in years:
                each[y] += spent[y]
            fixed, variable = fixed + f, variable + v
        ulae = 0.0
        if ulae_name is not None and ulae_name in table:
            paid = _paid(g, sources, c if by_cov else None, years)
            ulae = float(table[ulae_name]) / paid if paid > 0 else 0.0
        known = "earned_exposure" in prem and all(prem.earned_exposure[y] > 0 for y in years)
        return Expenses(
            fixed,
            variable,
            parts,
            ulae,
            {int(y): each[y] / float(prem.earned_exposure[y]) for y in years} if known else None,
            tuple(concerns),
        )

    return step


def _by_exposure(
    spent: pd.DataFrame, rule: ExpenseRule, prem: pd.DataFrame, company: pd.DataFrame, years: Sequence[int], cat: str
) -> tuple[float, float, dict[int, float]]:
    """(fixed ratio, variable ratio, fixed dollars by year) when every exposure carries the same fixed dollars.

    Works from the company's total for the category, whatever split by coverage the
    carrier reports, so the coverages together still add up to that total.
    """
    if any("earned_exposure" not in x or not (x.earned_exposure.reindex(years) > 0).all() for x in (prem, company)):
        raise ValueError(f"'{cat}' is spread by exposure, which needs earned exposures in the expense years")
    total = spent[spent.calendar_year.isin(years)].groupby("calendar_year").amount.sum().reindex(years, fill_value=0.0)
    dollars = total * float(rule.fixed) * prem.earned_exposure[years] / company.earned_exposure[years]  # type: ignore[arg-type]
    column = f"{rule.basis}_premium"
    variable = float(total.sum()) * (1 - float(rule.fixed)) / float(company[column][years].sum())  # type: ignore[arg-type]
    return float(dollars.sum()) / float(prem[column][years].sum()), variable, {y: float(dollars[y]) for y in years}


def _loads(c: str, fees: bool = False):
    def step(g: Mapping[str, Any]) -> dict[str, Decided]:
        s = g[f"losses/{c}"]
        now = s[s.evaluation_date == s.evaluation_date.max()].assign(year=lambda d: year_of(d.origin_start, g["settings.year_begins"]))
        plain, cat = (
            now[~now["cat"]].set_index("year"),
            now[now["cat"]].groupby("year")[["incurred_loss", "incurred_alae"]].sum().sum(axis=1),
        )
        excess = plain.incurred_excess if "incurred_excess" in plain else plain.incurred_loss * 0.0
        below = plain.incurred_loss + plain.incurred_alae
        prem, level = g[f"premium/{c}"].earned_premium, g[f"on-level/{c}"].value
        fee = g[f"fees/{c}"] if fees else {}
        on = pd.Series({y: float(p) * level.get(y, 1.0) + fee.get(y, 0.0) for y, p in prem.items()})
        n = g[f"years/{c}"]
        # a year with premium and no claims counts as one of the years
        below = below.reindex(below.index.union(prem.index[prem > 0]), fill_value=0.0)

        def options(top: pd.Series, bottom: pd.Series) -> dict[str, float]:
            out = {"none": 0.0}
            for label, last in (("all years", None), (f"last {n} years", n)):
                b = bottom if last is None else bottom.iloc[-last:]
                out[label] = float(top.reindex(b.index).fillna(0).sum() / b.sum()) if b.sum() > 0 else 0.0
            return out

        return {
            "excess": decide(g[f"choice.excess load/{c}"], options(excess, below)),
            "catastrophe": decide(g[f"choice.catastrophe ratio/{c}"], options(cat, on)),
        }

    return step


def _years(c: str, california: bool = False):
    """How many of the latest years the indication uses: as set, or by the state's rule on credibility."""

    def step(g: Mapping[str, Any]) -> int:
        n = g["settings.years"]
        n = n[c] if isinstance(n, Mapping) else n
        if n is not None:
            return int(n)
        if not california:
            return USUAL_YEARS
        prem = g[f"premium/{c}"].earned_premium
        claims = [u.claims for u in sorted(g[f"ultimates/{c}"], key=lambda u: u.year) if u.year in prem.index and prem[u.year] > 0]
        return years_needed(claims, float(g["choice.full credibility claims"])) if claims else USUAL_YEARS

    return step


def _profit(g: Mapping[str, Any]) -> Decided:
    target = g["settings.target_return"]
    return decide(g["choice.profit provision"], {} if target is None else {"target return": target.provision})


def _outside_loads(c: str):
    """Modeled catastrophe loss and the net cost of reinsurance, per exposure."""

    def step(g: Mapping[str, Any]) -> dict[str, float]:
        cat, ri = (g["settings.modeled_cat"] or {}).get(c), (g["settings.reinsurance"] or {}).get(c)
        return {
            "modeled": 0.0 if cat is None else cat.per_exposure,
            "reinsurance": 0.0 if ri is None else ri.per_exposure,
        }

    return step


def average_term(g: Any, detail: bool) -> float:
    """Average policy term in years, over the policies sold where the data shows them. California trends to it, in whole months as its template asks."""
    t = g["policy_transactions"] if detail else None
    mix = _past_terms(g) if t is None else term_mix(getattr(t, "frame", t))
    return round(float(sum(months * share for months, share in mix.items()))) / 12.0


def _indication(c: str, method: str = "loss ratio", fees: bool = False, detail: bool = False):
    def step(g: Mapping[str, Any]) -> CoverageIndication:
        term, life = g["settings.term_months"] / 12, g["settings.in_effect_months"] / 12
        start = year_fraction(g["settings.effective"])
        to_loss, to_prem = average_accident_date_future(start, term, life), average_written_date_future(start, life)
        trend, ptrend = g[f"trend/{c}"].annual, g[f"premium trend/{c}"].annual
        prem, level, exp = g[f"premium/{c}"], g[f"on-level/{c}"].value, g[f"expenses/{c}"]
        ult = {u.year: u for u in g[f"ultimates/{c}"]}
        years = [y for y in sorted(ult) if y in prem.index and prem.earned_premium[y] > 0][-g[f"years/{c}"] :]
        middle = 0.5 - year_lag(g["settings.year_begins"])  # of a year, from January 1 of the year it is named for
        # how long losses and premium grow, from a year of experience to the new rates
        grow_loss = lambda y: max(to_loss - (y + middle), 0.0)
        grow_prem = lambda y: max(to_prem - (y + middle - term / 2), 0.0)
        if method == "california":  # the Department counts days, the same for both
            begins = g["settings.year_begins"]
            last = int(year_of(pd.Series([pd.Timestamp(g["settings.valuation"])]), begins)[0])
            first = g["settings.trend_period"]
            if first is None:
                first = trend_period(g["settings.effective"], (year_start(last + 1, begins) - pd.Timedelta(days=1)).date(), average_term(g, detail), life)
            grow_loss = grow_prem = lambda y: max(first + last - y, 0.0)
        fee = g[f"fees/{c}"] if fees else {}
        if fees and set(years) - set(fee):
            raise ValueError(f"the fees have nothing for {', '.join(map(str, sorted(set(years) - set(fee))))}; give a zero if there were none")
        if not years:
            raise ValueError("no year has both premium and losses")
        ulae = 0.0 if method == "california" else exp.ulae  # that formula's expense standard already covers it
        rows = []
        for y in years:
            u = ult[y]
            # shown as a factor on reported losses, whichever method set the ultimate
            shown = u.selected / u.reported if u.reported else 1.0
            rows.append(
                ExperienceYear(
                    y,
                    float(prem.earned_premium[y]),
                    level.get(y, 1.0),
                    trend_factor(ptrend, grow_prem(y)),
                    u.reported if u.reported else u.selected,
                    shown,
                    trend_factor(trend, grow_loss(y)),
                    1.0 + ulae,
                    fee.get(y, 0.0),
                )
            )
        loads = g[f"loads/{c}"]
        profit = float(g["profit provision"].value)
        base = loss_ratio_indication(rows, exp.fixed, exp.variable, profit)
        excess, cat = float(loads["excess"].value), float(loads["catastrophe"].value) * (1.0 + ulae)
        outside = g[f"outside loads/{c}"]
        now = 0.0  # average projected premium at current rates
        if any(outside.values()) or method == "pure premium":
            if "earned_exposure" not in prem or not prem.earned_exposure[years].sum() > 0:
                raise ValueError("this needs earned exposures beside earned premium")
            now = sum(r.projected_premium for r in rows) / float(prem.earned_exposure[years].sum())
        modeled, reinsured = (outside[k] / now if outside[k] else 0.0 for k in ("modeled", "reinsurance"))
        ratio = base.selected_loss_ratio * (1.0 + excess) + cat + modeled + reinsured
        change = loss_ratio_indicated_change(ratio, exp.fixed, exp.variable, profit)
        n = sum(ult[y].claims for y in years)
        z = square_root_credibility(n, float(g["choice.full credibility claims"]))
        permissible = 1 - exp.variable - profit
        options = {"no change": 0.0, "net trend over the rate period": (1 + trend) ** life / (1 + ptrend) ** life - 1}
        by_exposure = band = None
        if method == "pure premium":
            if exp.fixed_per_exposure is None:
                raise ValueError("the pure premium method needs earned exposures in the expense years")
            grow = float(g[f"choice.fixed expense trend/{c}"])
            spent = {
                y: v * trend_factor(grow, max(to_prem - (y + 0.5), 0.0)) for y, v in exp.fixed_per_exposure.items()
            }
            f = decide(
                g[f"choice.fixed expense/{c}"],
                {"latest year": spent[max(spent)], "average of the years": sum(spent.values()) / len(spent)},
            )
            other = g[f"choice.outside pure premium/{c}"]
            by_exposure = pure_premium(
                sum(r.projected_loss_and_lae for r in rows),
                sum(r.projected_premium for r in rows),
                {y: float(prem.earned_exposure[y]) for y in years},
                excess=excess,
                catastrophe=cat * now,
                modeled=outside["modeled"],
                reinsurance=outside["reinsurance"],
                fixed_expense=float(f.value),
                variable_expense=exp.variable,
                profit=profit,
                outside=None if other is None else float(other),
            )
            change = by_exposure.change
            if by_exposure.outside_change is not None:
                options["outside pure premium"] = by_exposure.outside_change
        elif method == "california":
            band = california(ratio, z, trend, ptrend, g["settings.effective"], g["settings.california"][c])
            change, permissible = band.maximum_own, band.band.max_denom / (1 - band.band.fixed_investment_income)
            options = {"net trend since the prior rates": band.complement}  # the regulation leaves no other
        complement = decide(g[f"choice.complement/{c}"], options)
        if band is not None and complement.label not in options:
            raise ValueError("California sets the complement of credibility; it cannot be entered")
        return CoverageIndication(
            replace(base, variable_permissible_loss_ratio=permissible),
            excess,
            cat,
            ratio,
            change,
            n,
            z,
            float(complement.value),
            credibility_weighted(z, change, float(complement.value)),
            modeled,
            reinsured,
            method,
            by_exposure,
            band,
        )

    return step


def _filed(c: str):
    def step(g: Mapping[str, Any]) -> Decided:
        i: CoverageIndication = g[f"indication/{c}"]
        options = {"credibility weighted": i.credibility_weighted_change, "indicated": i.indicated_change, "none": 0.0}
        if i.permitted is not None:
            options |= {"highest permitted": i.permitted.maximum, "lowest permitted": i.permitted.minimum}
            if g[f"choice.filed change/{c}"] == UNDECIDED:
                return Decided(i.permitted.maximum, UNDECIDED.label, options)
        return decide(g[f"choice.filed change/{c}"], options)

    return step


def coverage_weights(g: Any, coverages: Sequence[str]) -> dict[str, float]:
    """What coverages are combined with: the latest year's premium at current rates.

    California's application combines them with that premium trended to the new
    rates and with fees added ("adjusted earned premium"), so a run under its
    formula does too.
    """
    out = {}
    for c in coverages:
        i = g[f"indication/{c}"]
        out[c] = (
            float(i.exhibit.years[-1].projected_premium)
            if i.permitted is not None
            else float(g[f"premium/{c}"].earned_premium.iloc[-1] * list(g[f"on-level/{c}"].value.values())[-1])
        )
    return out


def _overall(coverages: Sequence[str]):
    def step(g: Mapping[str, Any]) -> dict[str, float]:
        """Changes weighted by ``coverage_weights``."""
        w = coverage_weights(g, coverages)
        total = sum(w.values())
        return {
            "indicated": sum(w[c] * g[f"indication/{c}"].indicated_change for c in coverages) / total,
            "credibility weighted": sum(w[c] * g[f"indication/{c}"].credibility_weighted_change for c in coverages)
            / total,
            "filed": sum(w[c] * g[f"filed/{c}"].value for c in coverages) / total,
        }

    return step
