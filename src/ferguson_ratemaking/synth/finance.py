"""Generator step 7: expenses and investment income.

Adds what a carrier spends to write and run the business, and what it earns on
the money it holds, year by year. These feed the expense and profit parts of
an indication (fixed and variable expense ratios, ULAE load, investment income
offset), and California's prior approval template.

How (data model doc, section 4.5, step 7):

* **Variable expenses** move with premium: commissions (plus a contingent
  commission in profitable years), part of other acquisition, premium tax and
  licences and fees, excluded expenses (CCR 2644.10 items, which California
  takes out of the rate).
* **Fixed expenses** move with activity and inflation: other acquisition per
  new policy, general expense per earned car-year, ULAE per reported claim
  (plus a small share of paid loss). Fixed amounts are set in 2025 dollars and
  scaled by CPI all items.
* Each item gets a small yearly noise, so the ratios are not perfectly flat.
* **Fees**: installment fees per policy term (other income).
* **Investment yield** follows Treasury rates (5-year and 3-month, Federal
  Reserve H.15 via FRED) with a lag, as a bond portfolio would.
* **Regulator parameters**: California's efficiency standard, leverage factors,
  reserves ratios and risk-free rate as filed in a recent CDI template.

Expenses are allocated to coverages (written premium for premium-based items,
earned car-years for general expense, reported claims for ULAE).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CarrierConfig, LineTemplate, load_carrier
from .develop import Development, develop
from .lifecycle import Lifecycle, summarise
from .risk import DATA, Claims, generate

STEP = 7
LIABILITY = ("BI", "PD", "MP", "UM")


@dataclass
class Finance:
    expenses: pd.DataFrame        # long: calendar_year, coverage, item, amount
    summary: pd.DataFrame         # by calendar year: premium, losses, each expense item, ratios
    investment: pd.DataFrame      # by calendar year: yields
    truth: dict
    checks: dict

    def write(self, folder: str | Path) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.expenses.to_csv(out / "expenses_by_year.csv", index=False)
        self.summary.to_csv(out / "financial_summary_by_year.csv", index=False)
        self.investment.to_csv(out / "investment_yield_by_year.csv", index=False)
        (out / "true_expenses.json").write_text(json.dumps(self.truth, indent=1))
        (out / "finance_checks.json").write_text(json.dumps(self.checks, indent=1, default=str))


def cpi_factor(years) -> pd.Series:
    cpi = pd.read_csv(DATA / "cpi_monthly.csv", comment="#", parse_dates=["month"]).set_index("month").CPIAUCSL
    annual = cpi.dropna().groupby(cpi.dropna().index.year).mean()
    return (annual / annual.loc[2025]).reindex(list(years))


def portfolio_yield(years) -> pd.DataFrame:
    r = pd.read_csv(DATA / "treasury_monthly.csv", comment="#", parse_dates=["month"]).set_index("month")
    a = r.groupby(r.index.year).mean() / 100
    rows = []
    for y in years:
        gs5 = float(a.GS5.loc[y - 3:y - 1].mean())
        bill = float(a.TB3MS.loc[y])
        rows.append({"calendar_year": y, "treasury_5y_prior3": round(gs5, 5), "treasury_3m": round(bill, 5),
                     "portfolio_yield": round(0.6 * gs5 + 0.4 * bill + 0.005 - 0.0025, 5)})
    return pd.DataFrame(rows)


def build_finance(carrier: CarrierConfig, t: LineTemplate, life: Lifecycle, cl: Claims, dev: Development) -> Finance:
    rng = np.random.default_rng([carrier.seed, STEP])
    s = t.raw["expenses"]
    fx, var = s["fixed_in_2025_dollars"], s["variable"]
    end = dev.valuation.year
    years = list(range(carrier.history_start.year, end + 1))
    covs = life.coverages
    yr = summarise(life, "Y")
    yr["calendar_year"] = pd.to_datetime(yr.period_start).dt.year
    yr = yr.set_index("calendar_year").loc[years]
    wp = pd.DataFrame({c: yr[f"written_premium_{c}"] for c in covs})
    ep = pd.DataFrame({c: yr[f"earned_premium_{c}"] for c in covs})
    ex = pd.DataFrame({c: yr[f"earned_exposure_{c}"] for c in covs})
    terms = life.terms.assign(y=pd.to_datetime(life.terms.term_start).dt.year)
    new_pols = terms[terms.kind == "new"].groupby("y").size().reindex(years, fill_value=0)
    n_terms = terms.groupby("y").size().reindex(years, fill_value=0)
    reg = dev.register.assign(ry=pd.to_datetime(dev.register.report_date).dt.year)
    reported = reg.groupby(["ry", "coverage"]).size().unstack(fill_value=0).reindex(index=years, columns=covs,
                                                                                    fill_value=0)
    ev = dev.events.merge(dev.register[["claim_id", "coverage"]], on="claim_id")
    ev["y"] = pd.to_datetime(ev.event_date).dt.year
    paid = ev.groupby(["y", "coverage"]).paid_loss.sum().unstack(fill_value=0).reindex(index=years, columns=covs,
                                                                                       fill_value=0)
    paid_dcc = ev.groupby(["y", "coverage"]).paid_dcc.sum().unstack(fill_value=0).reindex(index=years, columns=covs,
                                                                                          fill_value=0)
    infl = cpi_factor(years)

    def noise():
        return float(np.exp(s["noise_sd"] * rng.standard_normal() - s["noise_sd"] ** 2 / 2))

    def share(df):
        tot = df.sum(axis=1).replace(0, np.nan)
        return df.div(tot, axis=0).fillna(0)

    # calendar-year incurred loss ratio for the contingent commission: accident-year ultimates as a proxy
    ult = cl.claims.groupby("accident_year").ultimate_loss.sum().reindex(years, fill_value=0)
    items: dict[str, pd.DataFrame] = {}
    for y in years:
        n = {k: noise() for k in ("comm", "oa", "gen", "tax", "lic", "ulae", "exc", "fee")}
        w, e, x = wp.loc[y], ep.loc[y], ex.loc[y]
        lr = ult.loc[y] / e.sum() if e.sum() else 1.0
        contingent = var["contingent_commission_rate"] * e.sum() if lr < var["contingent_if_loss_ratio_below"] else 0.0
        row = {
            "commission": var["commission_rate"] * w * n["comm"] + contingent * share(ep).loc[y],
            "other_acquisition": (fx["other_acquisition_per_new_policy"] * infl[y] * new_pols[y] * share(wp).loc[y]
                                  + var["other_acquisition_pct_written"] * w) * n["oa"],
            "general": (fx["general_per_car_year"] * infl[y] * x["BI"] * share(ex).loc[y]
                        + var["general_pct_earned"] * e) * n["gen"],
            "premium_tax": var["premium_tax_rate"] * w,
            "licenses_fees": var["licenses_fees_pct_written"] * w * n["lic"],
            "ulae": (fx["ulae_per_reported_claim"] * infl[y] * reported.loc[y]
                     + var["ulae_pct_paid_loss"] * paid.loc[y]) * n["ulae"],
            "excluded_expense": var["excluded_pct_written"] * w * n["exc"],
            "installment_fee_income": fx["installment_fee_per_term"] * infl[y] * n_terms[y] * share(wp).loc[y] * n["fee"],
        }
        for k, v in row.items():
            items.setdefault(k, pd.DataFrame(index=years, columns=covs, dtype=float)).loc[y] = v
    long = []
    for k, df in items.items():
        d = df.reset_index(names="calendar_year").melt(id_vars="calendar_year", var_name="coverage", value_name="amount")
        d["item"] = k
        long.append(d)
    expenses = pd.concat(long, ignore_index=True)[["calendar_year", "coverage", "item", "amount"]]
    expenses["amount"] = expenses.amount.astype(float).round(2)
    expenses = expenses.sort_values(["calendar_year", "item", "coverage"]).reset_index(drop=True)

    summ = pd.DataFrame({"written_premium": wp.sum(axis=1), "earned_premium": ep.sum(axis=1),
                         "earned_car_years_BI": ex["BI"], "paid_loss": paid.sum(axis=1),
                         "paid_dcc": paid_dcc.sum(axis=1), "new_policies": new_pols, "policy_terms": n_terms})
    for k, df in items.items():
        summ[k] = df.sum(axis=1).astype(float)
    acq = ["commission", "other_acquisition", "premium_tax", "licenses_fees"]
    summ["acquisition_ratio_to_written"] = summ[acq].sum(axis=1) / summ.written_premium
    summ["general_ratio_to_earned"] = summ.general / summ.earned_premium
    summ["ulae_ratio_to_earned"] = summ.ulae / summ.earned_premium
    summ["total_expense_ratio_excl_dcc"] = (summ[acq].sum(axis=1) / summ.written_premium
                                            + (summ.general + summ.ulae) / summ.earned_premium)
    summ = summ.round(4).reset_index(names="calendar_year")
    inv = portfolio_yield(years)
    inv["federal_income_tax_on_investment"] = s["investment"]["federal_income_tax_on_investment"]

    truth = {"fixed_in_2025_dollars": fx, "variable": var, "noise_sd": s["noise_sd"],
             "cdi_parameters": s["cdi_parameters"], "marketing_system": s["marketing_system"],
             "cpi_factor": {int(k): round(float(v), 5) for k, v in infl.items()}}
    eff = s["cdi_parameters"]["efficiency_standard"]
    liab_w = float(wp[list(LIABILITY)].sum().sum() / wp.sum().sum())
    std = liab_w * eff["liability"][s["marketing_system"]] + (1 - liab_w) * eff["physical_damage"][s["marketing_system"]]
    last3 = summ[summ.calendar_year > end - 3]
    checks = {
        "expense_ratio_last_3_years": round(float(last3.total_expense_ratio_excl_dcc.mean()), 4),
        "cdi_efficiency_standard_weighted": round(std, 4),
        "expense_ratio_by_year": dict(zip(summ.calendar_year.astype(int), summ.total_expense_ratio_excl_dcc)),
        "ulae_to_paid_loss_last_3_years": round(float(last3.ulae.sum() / last3.paid_loss.sum()), 4),
        "portfolio_yield_by_year": dict(zip(inv.calendar_year.astype(int), inv.portfolio_yield)),
        "allocated_sums_match": bool(np.isclose(expenses.amount.sum(), sum(df.to_numpy(float).sum()
                                                                       for df in items.values()), atol=1.0)),
    }
    return Finance(expenses=expenses, summary=summ, investment=inv, truth=truth, checks=checks)


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("python -m ferguson_ratemaking.synth.finance <carrier.json or name> <output folder>")
    carrier, template = load_carrier(argv[1])
    life, cl = generate(carrier, template)
    d = develop(carrier, template, cl)
    f = build_finance(carrier, template, life, cl, d)
    for x in (life, cl, d, f):
        x.write(argv[2])
    print(json.dumps(f.checks, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv)
