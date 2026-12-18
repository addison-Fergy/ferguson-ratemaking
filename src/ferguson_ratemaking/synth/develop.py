"""Generator step 6: develop every claim over time.

Step 5 gave each claim its final (ultimate) cost. Here each claim gets the
history a claims system would record, in the spirit of SynthETIC (Avanzi et
al. 2021): when it is reported, when and how much is paid, how the adjuster's
case reserve moves, and when it closes. Claims that close without payment are
added too. Cutting this history at a valuation date gives the triangles.

How (data model doc, section 4.5, step 6):

* **Report.** Delay after the accident is exponential, with a share reported
  late (a second, longer exponential). Settings in the template's
  ``development`` block, by coverage.
* **Settlement.** Days from report to final payment are lognormal; bigger
  claims take longer (median scales with size to a small power).
* **Payments.** A Poisson number of partial payments at random times before
  the final one; the final payment is the largest on average. DCC is paid
  alongside loss in the same proportions. Total paid equals the ultimate
  exactly.
* **Case reserves.** At report the adjuster sets a case reserve: the true
  amount still to pay times a lognormal error whose mean is below 1 for injury
  coverages (early under-reserving). Each payment resets it with the bias and
  noise shrinking as the claim matures. Zero at close.
* **Closed without payment.** Extra reported claims (a share of paying claims
  by coverage) that carry a case reserve for a while and close at zero.

Outputs the claims register with dates and status, every claim event, and
annual triangles at the valuation date (paid and case loss and DCC, reported,
closed with and without payment, by coverage, accident year and age).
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
from .risk import Claims, generate

STEP = 6
LIABILITY = ("BI", "PD", "MP", "UM")
MAX_EXTRA = 6


@dataclass
class Development:
    register: pd.DataFrame        # one row per claim (paying and closed without payment)
    events: pd.DataFrame          # report, payments, case changes, close
    triangles: pd.DataFrame       # long: coverage, cat, accident_year, age_months, measures
    valuation: date
    checks: dict

    def write(self, folder: str | Path) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.register.to_csv(out / "claims_register.csv", index=False)
        self.events.to_csv(out / "claim_events.csv.gz", index=False)
        self.triangles.to_csv(out / "triangles_annual.csv", index=False)
        (out / "development_checks.json").write_text(json.dumps(self.checks, indent=1, default=str))


def _lnf(rng, mean, sd, size):
    """Lognormal factors with the given mean and log-sd."""
    sd = np.asarray(sd, float)
    return np.exp(np.log(mean) - sd * sd / 2 + sd * rng.standard_normal(size))


def _zero_pay(rng, claims: pd.DataFrame, dev: dict) -> pd.DataFrame:
    """Claims that are reported but close with no payment: copies of paying claims' circumstances."""
    out = []
    share = dev["closed_without_payment_share"]["values"]
    for cov, grp in claims[claims.cat_event == ""].groupby("coverage"):
        n = rng.poisson(share[cov] * len(grp))
        z = grp.sample(n=n, replace=True, random_state=np.random.RandomState(rng.integers(2 ** 31))).copy()
        z["ground_up"] = 0.0
        z["ultimate_loss"] = 0.0
        z["ultimate_dcc"] = 0.0
        out.append(z)
    return pd.concat(out, ignore_index=True) if out else claims.iloc[:0]


def develop(carrier: CarrierConfig, t: LineTemplate, cl: Claims, valuation: date | None = None) -> Development:
    rng = np.random.default_rng([carrier.seed, STEP])
    dev = t.raw["development"]
    valuation = valuation or date(carrier.history_start.year + carrier.years_history - 1, 12, 31)
    paying = cl.claims.copy()
    zero = _zero_pay(rng, paying, dev)
    reg = pd.concat([paying.assign(with_payment=True), zero.assign(with_payment=False)], ignore_index=True)
    reg = reg.sort_values(["accident_date", "policy_id", "coverage", "with_payment"], ascending=[True, True, True, False],
                          kind="stable").reset_index(drop=True)
    reg["claim_id"] = [f"C{i + 1:08d}" for i in range(len(reg))]
    n = len(reg)
    acc = pd.to_datetime(reg.accident_date).to_numpy("datetime64[D]")
    cov = reg.coverage.to_numpy()
    U = reg.ultimate_loss.to_numpy(float)
    D = reg.ultimate_dcc.to_numpy(float)
    pay = reg.with_payment.to_numpy(bool)

    def per(name, k):
        return np.array([dev[name]["values"][c][k] if isinstance(dev[name]["values"][c], list)
                         else dev[name]["values"][c] for c in cov], float)

    # report dates
    late = rng.random(n) < per("report_delay_days", 1)
    delay = np.where(late, rng.exponential(per("report_delay_days", 2)), rng.exponential(per("report_delay_days", 0)))
    report = acc + np.round(delay).astype("timedelta64[D]")

    # settlement: median scales with size over the coverage's median paying claim
    med = reg[pay].groupby("coverage").ultimate_loss.median()
    size = np.where(pay, U / reg.coverage.map(med).to_numpy(float), 1.0)
    s_med = np.where(pay, per("settlement_days", 0) * np.power(np.maximum(size, 1e-3), per("settlement_days", 2)),
                     per("zero_close_days", 0))
    s_sd = np.where(pay, per("settlement_days", 1), 0.8)
    settle_days = np.maximum(1, np.round(s_med * np.exp(s_sd * rng.standard_normal(n))))
    close = report + settle_days.astype("timedelta64[D]")

    # partial payments and their shares
    extra = np.where(pay, np.minimum(rng.poisson(per("extra_payments", 0)), MAX_EXTRA), 0)
    times = np.sort(rng.random((n, MAX_EXTRA)), axis=1)
    weights = rng.gamma(1.0, 1.0, (n, MAX_EXTRA + 1))
    weights[:, MAX_EXTRA] = rng.gamma(4.0, 1.0, n)
    bias0, sd0 = per("case_reserve", 0), per("case_reserve", 1)
    noise = rng.standard_normal((n, MAX_EXTRA + 1))
    # a claim that will close at zero still carries a reserve: about a fifth of a median paying claim
    zero_case = reg.coverage.map(med).to_numpy(float) * 0.2 * np.exp(0.8 * rng.standard_normal(n) - 0.32)

    rows = []
    cid = reg.claim_id.to_numpy()
    for i in range(n):
        if not pay[i]:
            c0 = round(float(zero_case[i]), 2)
            rows.append((cid[i], report[i], "report", 0.0, 0.0, c0, 0.0))
            rows.append((cid[i], close[i], "close", 0.0, 0.0, 0.0, 0.0))
            continue
        k = int(extra[i])
        w = np.concatenate([weights[i, :k], weights[i, MAX_EXTRA:]])
        w = w / w.sum()
        amounts = np.round(U[i] * w, 2)
        amounts[-1] = round(U[i] - amounts[:-1].sum(), 2)
        dccs = np.round(D[i] * w, 2)
        dccs[-1] = round(D[i] - dccs[:-1].sum(), 2)
        when = [report[i] + np.timedelta64(int(round(times[i, j] * settle_days[i])), "D") for j in range(k)] + [close[i]]
        ratio = D[i] / U[i] if U[i] > 0 else 0.0

        def case(j, remaining):
            prog = j / (k + 1)
            f = np.exp(np.log(bias0[i] ** (1 - prog)) - (sd0[i] * (1 - prog)) ** 2 / 2
                       + sd0[i] * (1 - prog) * noise[i, j])
            return round(float(remaining * f), 2)
        c = case(0, U[i])
        rows.append((cid[i], report[i], "report", 0.0, 0.0, c, round(c * ratio, 2)))
        paid = 0.0
        for j in range(k + 1):
            paid += amounts[j]
            last = j == k
            c = 0.0 if last else case(j + 1, U[i] - paid)
            rows.append((cid[i], when[j], "close" if last else "payment", float(amounts[j]), float(dccs[j]), c,
                         round(c * ratio, 2)))
    events = pd.DataFrame(rows, columns=["claim_id", "event_date", "event", "paid_loss", "paid_dcc", "case_loss",
                                         "case_dcc"])
    events["event_date"] = pd.to_datetime(events.event_date).dt.date
    events = events.sort_values(["event_date", "claim_id"], kind="stable").reset_index(drop=True)

    reg["report_date"] = pd.to_datetime(report).date
    reg["close_date"] = pd.to_datetime(close).date
    v = np.datetime64(valuation)
    reg["status_at_valuation"] = np.select([report > v, close <= v], ["not yet reported", "closed"], "open")
    reg["accident_year"] = pd.to_datetime(reg.accident_date).dt.year
    cols = ["claim_id", "policy_id", "vehicle_id", "txn_id", "coverage", "accident_year", "accident_date",
            "report_date", "close_date", "with_payment", "cat_event", "ground_up", "deductible", "limit",
            "ultimate_loss", "ultimate_dcc", "status_at_valuation"]
    reg = reg[cols]
    tri = triangles(reg, events, valuation)
    return Development(register=reg, events=events, triangles=tri, valuation=valuation,
                       checks=checks(reg, events, tri, t, valuation,
                                     cl.checks.get("schedule_p_liability", {}).get("bucket", "$10M to $100M")))


def triangles(reg: pd.DataFrame, events: pd.DataFrame, valuation: date) -> pd.DataFrame:
    """Annual triangles: each accident year at 12, 24, ... months, up to the valuation date."""
    ev = events.merge(reg[["claim_id", "coverage", "accident_year", "cat_event"]], on="claim_id")
    ev["d"] = pd.to_datetime(ev.event_date)
    rg = reg.assign(r=pd.to_datetime(reg.report_date), c=pd.to_datetime(reg.close_date))
    ev = ev.sort_values(["d"], kind="stable")
    rows = []
    first = int(reg.accident_year.min())
    for e in range(first, valuation.year + 1):
        cut = pd.Timestamp(e, 12, 31)
        if cut > pd.Timestamp(valuation):
            break
        upto = ev[ev.d <= cut]
        key = ["coverage", "cat_event", "accident_year"]
        paid = upto.groupby(key)[["paid_loss", "paid_dcc"]].sum()
        last = upto.groupby("claim_id").tail(1)
        case = last.groupby(key)[["case_loss", "case_dcc"]].sum()
        r = rg[rg.r <= cut]
        counts = r.groupby(key).agg(reported=("claim_id", "size"))
        closed = r[r.c <= cut]
        cw = closed[closed.with_payment].groupby(key).size().rename("closed_with_payment")
        cn = closed[~closed.with_payment].groupby(key).size().rename("closed_without_payment")
        t = paid.join(case, how="outer").join(counts, how="outer").join(cw, how="outer").join(cn, how="outer")
        t = t.fillna(0).reset_index()
        t = t[t.accident_year <= e]
        t["age_months"] = (e - t.accident_year + 1) * 12
        t["evaluation_date"] = cut.date()
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out["cat_event"] = out.cat_event != ""
    out = out.rename(columns={"cat_event": "cat"})
    out = out.groupby(["coverage", "cat", "accident_year", "age_months", "evaluation_date"], as_index=False).sum()
    for c in ("reported", "closed_with_payment", "closed_without_payment"):
        out[c] = out[c].astype(int)
    out["incurred_loss"] = (out.paid_loss + out.case_loss).round(2)
    out["incurred_dcc"] = (out.paid_dcc + out.case_dcc).round(2)
    num = [c for c in out.columns if c.startswith(("paid_", "case_", "incurred_"))]
    out[num] = out[num].round(2)
    return out.sort_values(["coverage", "cat", "accident_year", "age_months"]).reset_index(drop=True)


def link_ratios(tri: pd.DataFrame, measure: str, coverages) -> dict:
    """Volume-weighted age-to-age factors, non-catastrophe, over all accident years."""
    t = tri[tri.coverage.isin(coverages) & ~tri.cat].groupby(["accident_year", "age_months"])[measure].sum().unstack()
    out = {}
    for a, b in zip(t.columns[:-1], t.columns[1:]):
        ok = t[b].notna() & t[a].notna() & (t[a] > 0)
        if ok.any():
            out[f"{a}-{b}"] = round(float(t.loc[ok, b].sum() / t.loc[ok, a].sum()), 4)
    return out


def checks(reg, events, tri, t: LineTemplate, valuation: date, bucket: str = "$10M to $100M") -> dict:
    tri = tri.assign(paid=tri.paid_loss + tri.paid_dcc, incurred=tri.incurred_loss + tri.incurred_dcc)
    paid_total = events.groupby("claim_id")[["paid_loss", "paid_dcc"]].sum()
    r = reg.set_index("claim_id")
    bench = json.loads((Path(__file__).parent / "data" / "schedule_p_ppauto_benchmarks.json").read_text())
    out = {
        "claims": int(len(reg)), "closed_without_payment": int((~reg.with_payment).sum()),
        "status_at_valuation": reg.status_at_valuation.value_counts().to_dict(),
        "paid_equals_ultimate_at_runoff": bool(np.allclose(paid_total.paid_loss, r.loc[paid_total.index, "ultimate_loss"],
                                                           atol=0.01)),
        "link_ratios": {}, "benchmarks": {},
    }
    for cov in sorted(tri.coverage.unique()):
        out["link_ratios"][cov] = {"paid": link_ratios(tri, "paid", [cov]),
                                   "incurred": link_ratios(tri, "incurred", [cov]),
                                   "reported_count": link_ratios(tri, "reported", [cov])}
    out["link_ratios"]["liability"] = {"paid": link_ratios(tri, "paid", LIABILITY),
                                       "incurred": link_ratios(tri, "incurred", LIABILITY)}
    liab_prem_bucket = bucket  # Schedule P peers of the same size as in step 5
    b = bench["size_buckets"][liab_prem_bucket]["link_ratios"]
    out["benchmarks"]["schedule_p_" + liab_prem_bucket] = {
        m: {k: [v["p10"], v["p50"], v["p90"]] for k, v in list(b[src].items())[:6]}
        for m, src in (("paid", "paid"), ("incurred", "case_incurred"))}
    out["benchmarks"]["csaa"] = t.raw["development"]["benchmarks"]
    return out


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("python -m ferguson_ratemaking.synth.develop <carrier.json or name> <output folder>")
    carrier, template = load_carrier(argv[1])
    _, cl = generate(carrier, template)
    d = develop(carrier, template, cl)
    cl.write(argv[2])
    d.write(argv[2])
    print(json.dumps(d.checks, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv)
