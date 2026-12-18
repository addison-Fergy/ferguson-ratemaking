"""Generator step 4: simulate the policy lifecycle.

Plays the carrier forward month by month over its whole history and records
every premium transaction the way a policy system would: new business,
renewals, mid-term endorsements, cancellations and reinstatements.

How (data model doc, section 4.5, step 4):

* **Start** from the step 2 book: each policy's first term starts on its
  effective date in year one.
* **Each month**, in order:
  1. Terms ending this month renew with the retention probability, lowered
     when the renewal price rises sharply (price elasticity). At renewal,
     drivers gain a year of licence, vehicles a year of age and the household
     a year of tenure (persistency band).
  2. Mid-term events at monthly rates: add a vehicle, remove a vehicle, move
     garaging location, change deductible, cancel (insured's request or
     non-payment), and reinstate some non-payment cancellations.
  3. New business fills the gap to the growth target, with a spring peak.
     New policies come from a second step 2 draw, so they share the book's mix.
* **Pricing.** Every transaction is priced with the fast rater on the manual in
  effect on the term's effective date (new and renewal business on or after a
  rate change's date takes the new rates). A term's premium is the annual
  premium times months/12; a mid-term change is booked as the change in annual
  premium, pro rata for the days left in the term. Because the same rater set
  every booked amount, re-rating any row later gives the identical number
  (``tie_out``).

Outputs one row per vehicle per transaction, with the vehicle's rating
characteristics, the annual premium by coverage after the transaction, and the
written premium by coverage. ``summarise`` turns them into written and earned
premium and exposures by calendar period.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .book import Book, draw_book
from .config import CarrierConfig, LineTemplate, load_carrier
from .manual import Manual, build_history, rate_vehicles

STEP = 4

#: Monthly event rates per policy and behaviour settings. Assumed values, chosen
#: to look like a standard personal auto book; a line template may override them
#: under "lifecycle".
DEFAULTS = {
    "add_vehicle": 0.004,
    "remove_vehicle": 0.003,
    "move": 0.003,
    "change_deductible": 0.002,
    "cancel_insured": 0.004,
    "cancel_nonpayment": 0.003,
    "cancel_nonpayment_first_term_multiplier": 2.0,
    "reinstate_share": 0.3,          # of non-payment cancellations, within 30 days
    "price_elasticity": 1.5,         # renewal probability x exp(-e x max(0, price change))
    "seasonality": [0.85, 0.9, 1.1, 1.2, 1.15, 1.05, 1.0, 1.0, 0.95, 0.95, 0.9, 0.95],
    "source": "assumed",
}

TXN_TYPES = ("new", "renewal", "endorsement", "cancellation", "reinstatement")


def _settings(t: LineTemplate) -> dict:
    return {**DEFAULTS, **t.raw.get("lifecycle", {})}


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    for day in (d.day, 30, 29, 28):
        try:
            return date(year, month, day)
        except ValueError:
            continue
    raise ValueError(d)


def _version_on(manuals: list[Manual], d) -> int:
    v = 0
    for m in manuals:
        if m.effective_date <= d:
            v = m.version
    return v


@dataclass
class Lifecycle:
    transactions: pd.DataFrame
    terms: pd.DataFrame
    coverages: list[str]
    checks: dict
    policies: pd.DataFrame

    def write(self, folder: str | Path) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.transactions.to_csv(out / "policy_transactions.csv.gz", index=False)
        self.terms.to_csv(out / "policy_terms.csv", index=False)
        summarise(self, "Y").to_csv(out / "premium_exposure_by_year.csv", index=False)
        (out / "lifecycle_checks.json").write_text(json.dumps(self.checks, indent=1, default=str) + "\n")


class _Sim:
    def __init__(self, carrier: CarrierConfig, t: LineTemplate, book: Book, manuals: list[Manual]):
        self.c, self.t, self.manuals = carrier, t, manuals
        self.s = _settings(t)
        self.rng = np.random.default_rng([carrier.seed, STEP])
        self.covs = manuals[-1].coverages
        self.levels = {v.name: v.order for v in t.variables}
        self.txn: list[pd.DataFrame] = []
        self.terms: list[dict] = []
        self.next_policy = len(book.policies) + 1
        self.width = max(7, len(str(len(book.policies))))
        self.next_vehicle: dict[str, int] = {}
        self.pool_policies = pd.DataFrame()
        self.pool_vehicles = pd.DataFrame()
        self.pool_draws = 0

        veh = book.vehicles.copy()
        pol = book.policies.set_index("policy_id")
        self.vehicles = veh
        self._next_label = int(veh.index.max()) + 1
        self.last_annual: dict[str, float] = {}
        self.policies = self._init_policies(pol)
        self.next_vehicle = veh.groupby("policy_id").size().add(1).to_dict()

    # ---- state ------------------------------------------------------------
    def _init_policies(self, pol: pd.DataFrame) -> pd.DataFrame:
        band_lo = {"Less than 3 years": 0.0, "3 to 5 years": 3.0, "6 or more years": 6.0}
        tenure = []
        for b in pol.persistency:
            lo = band_lo[b]
            tenure.append(lo + (self.rng.uniform(0, 3) if lo < 6 else self.rng.exponential(5)))
        p = pd.DataFrame({
            "policy_id": pol.index,
            "term_no": 0,
            "term_start": pd.to_datetime(pol.effective_date).dt.date.values,
            "term_months": pol.term_months.values,
            "tenure_years_at_start": np.round(tenure, 2),
            "status": "pending",     # pending -> active -> (cancelled | lapsed)
            "cancel_date": None,
            "lapse_date": None,
        })
        p["term_end"] = [_add_months(d, int(m)) for d, m in zip(p.term_start, p.term_months)]
        return p.set_index("policy_id")

    def _draw_pool(self, n: int) -> None:
        self.pool_draws += 1
        pool = draw_book(self.c.resized(max(n, 500), seed=self.c.seed + 1000 * self.pool_draws), self.t)
        tag = f"X{self.pool_draws}-"
        pols = pool.policies.copy()
        pols["policy_id"] = tag + pols.policy_id
        self.pool_policies = pd.concat([self.pool_policies, pols], ignore_index=True)
        v = pool.vehicles.copy()
        v["pool_policy"] = tag + v.policy_id
        self.pool_vehicles = pd.concat([self.pool_vehicles, v], ignore_index=True)

    def _take_pool(self, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        if len(self.pool_policies) < n:
            self._draw_pool(max(2 * n, len(self.policies) // 2))
        pols, self.pool_policies = self.pool_policies.iloc[:n], self.pool_policies.iloc[n:]
        ids = set(pols.policy_id)
        is_ = self.pool_vehicles.pool_policy.isin(ids)
        vehs, self.pool_vehicles = self.pool_vehicles[is_], self.pool_vehicles[~is_]
        return pols, vehs

    # ---- pricing ----------------------------------------------------------
    def _annual(self, veh: pd.DataFrame, versions: pd.Series) -> pd.DataFrame:
        out = pd.DataFrame(0.0, index=veh.index, columns=self.covs)
        for v in sorted(set(versions)):
            idx = versions.index[versions == v]
            out.loc[idx] = rate_vehicles(self.manuals[v], veh.loc[idx]).to_numpy()
        return out

    def _book(self, veh: pd.DataFrame, kind: str, when: pd.Series, eff: pd.Series, annual_after: pd.DataFrame,
              written: pd.DataFrame) -> None:
        pol = self.policies.loc[veh.policy_id]
        rows = veh.copy()
        rows["txn_type"] = kind
        rows["txn_date"] = when.values
        rows["eff_date"] = eff.values
        rows["exp_date"] = pol.term_end.values
        rows["term_no"] = pol.term_no.values
        rows["term_start"] = pol.term_start.values
        rows["term_months"] = pol.term_months.values
        rows["manual_version"] = [_version_on(self.manuals, d) for d in pol.term_start.values]
        for cov in self.covs:
            rows[f"annual_{cov}"] = annual_after[cov].values
            rows[f"written_{cov}"] = written[cov].values
        self.txn.append(rows.drop(columns=["pool_policy"], errors="ignore"))

    def _term_share(self, veh: pd.DataFrame) -> np.ndarray:
        return self.policies.loc[veh.policy_id].term_months.to_numpy() / 12.0

    def _prorata(self, veh: pd.DataFrame, eff: pd.Series) -> np.ndarray:
        pol = self.policies.loc[veh.policy_id]
        days = np.array([(e - s).days for s, e in zip(pol.term_start, pol.term_end)], float)
        left = np.array([(e - d).days for d, e in zip(eff, pol.term_end)], float)
        return np.clip(left / days, 0, 1)

    def _versions(self, veh: pd.DataFrame) -> pd.Series:
        starts = self.policies.loc[veh.policy_id].term_start.values
        return pd.Series([_version_on(self.manuals, d) for d in starts], index=veh.index)

    def _issue(self, ids, kind: str) -> None:
        """Book a new or renewal term for every vehicle of these policies."""
        veh = self.vehicles[self.vehicles.policy_id.isin(ids)]
        if veh.empty:
            return
        annual = self._annual(veh, self._versions(veh))
        share = self._term_share(veh)
        written = annual.mul(share, axis=0).round(2)
        start = pd.Series(self.policies.loc[veh.policy_id].term_start.values, index=veh.index)
        self._book(veh, kind, start, start, annual, written)
        p = self.policies.loc[list(ids)]
        prem = written.groupby(veh.policy_id.values).sum().sum(axis=1)
        self.last_annual.update(annual.groupby(veh.policy_id.values).sum().sum(axis=1).to_dict())
        for pid, row in p.iterrows():
            self.terms.append({"policy_id": pid, "term_no": row.term_no, "term_start": row.term_start,
                               "term_end": row.term_end, "term_months": row.term_months, "kind": kind,
                               "manual_version": _version_on(self.manuals, row.term_start),
                               "vehicles": int((veh.policy_id == pid).sum()),
                               "written_premium": round(float(prem.get(pid, 0.0)), 2)})

    def _endorse(self, pids, when: pd.Series, mutate) -> None:
        """Apply ``mutate`` to these policies' vehicles; book the change pro rata."""
        before = self.vehicles[self.vehicles.policy_id.isin(pids)].copy()
        after = mutate(before.copy())
        allidx = before.index.union(after.index)
        b = before.reindex(allidx)
        a = after.reindex(allidx)
        pid = a.policy_id.fillna(b.policy_id)
        eff = pd.Series(pid.map(when).values, index=allidx)
        ver = pd.Series([_version_on(self.manuals, d) for d in self.policies.loc[pid].term_start.values],
                        index=allidx)
        ann_b = pd.DataFrame(0.0, index=allidx, columns=self.covs)
        ann_a = pd.DataFrame(0.0, index=allidx, columns=self.covs)
        if len(before):
            ann_b.loc[before.index] = self._annual(before, ver.loc[before.index]).to_numpy()
        if len(after):
            ann_a.loc[after.index] = self._annual(after, ver.loc[after.index]).to_numpy()
        rows = a.copy()
        gone = a.policy_id.isna()
        rows.loc[gone] = b.loc[gone]
        rows["policy_id"] = pid
        share = self._term_share(rows) * self._prorata(rows, eff)
        written = (ann_a - ann_b).mul(share, axis=0).round(2)
        changed = written.abs().sum(axis=1) > 0
        changed |= gone | b.policy_id.isna()
        rows["removed"] = gone
        rows["added"] = b.policy_id.isna()
        self._book(rows[changed], "endorsement", eff[changed], eff[changed], ann_a[changed], written[changed])
        self.vehicles = pd.concat([self.vehicles[~self.vehicles.policy_id.isin(pids)], after])

    def _cancel(self, pids, when: pd.Series, kind: str) -> None:
        veh = self.vehicles[self.vehicles.policy_id.isin(pids)]
        eff = pd.Series(veh.policy_id.map(when).values, index=veh.index)
        annual = self._annual(veh, self._versions(veh))
        share = self._term_share(veh) * self._prorata(veh, eff)
        written = -annual.mul(share, axis=0).round(2)
        rows = veh.copy()
        rows["cancel_reason"] = kind
        self._book(rows, "cancellation", eff, eff, annual * 0, written)
        self.policies.loc[list(pids), "status"] = "cancelled"
        self.policies.loc[list(pids), "cancel_date"] = list(when.loc[list(pids)])

    def _reinstate(self, pids, when: pd.Series) -> None:
        veh = self.vehicles[self.vehicles.policy_id.isin(pids)]
        eff = pd.Series(veh.policy_id.map(when).values, index=veh.index)
        annual = self._annual(veh, self._versions(veh))
        share = self._term_share(veh) * self._prorata(veh, eff)
        self._book(veh, "reinstatement", eff, eff, annual, annual.mul(share, axis=0).round(2))
        self.policies.loc[list(pids), "status"] = "active"

    # ---- aging at renewal --------------------------------------------------
    def _age(self, veh: pd.DataFrame, years: float) -> pd.DataFrame:
        veh = veh.copy()
        step = int(round(years))
        if step <= 0:
            return veh
        yl_levels = set(self.levels["years_licensed"])

        def older(s: str) -> str:
            if not s.isdigit() or int(s) >= 60:
                return s
            n = str(int(s) + step)
            return n if n in yl_levels else s
        veh["years_licensed"] = veh.years_licensed.map(older)
        va = self.levels["vehicle_age"]
        veh["vehicle_age"] = veh.vehicle_age.map(lambda s: va[min(va.index(s) + step, len(va) - 1)])
        return veh

    def _persistency(self, tenure: float) -> str:
        return "Less than 3 years" if tenure < 3 else ("3 to 5 years" if tenure < 6 else "6 or more years")

    # ---- the month loop ---------------------------------------------------
    def run(self) -> Lifecycle:
        start = self.c.history_start
        months = 12 * self.c.years_history
        end = _add_months(start, months)
        base_inforce = len(self.policies)
        for m in range(months):
            m0, m1 = _add_months(start, m), _add_months(start, m + 1)
            self._month(m, m0, m1, end, base_inforce)
        txn = pd.concat(self.txn, ignore_index=True)
        txn.insert(0, "txn_id", [f"T{i + 1:09d}" for i in range(len(txn))])
        for col in ("removed", "cancel_reason"):
            if col not in txn:
                txn[col] = None
        for col in ("added",):
            if col not in txn:
                txn[col] = False
        terms = pd.DataFrame(self.terms)
        life = Lifecycle(txn, terms, self.covs, {}, self.policies.reset_index())
        life.checks = checks(life, self.manuals, end)
        return life

    def _month(self, m: int, m0: date, m1: date, end: date, base_inforce: int) -> None:
        rng, s, pol = self.rng, self.s, self.policies
        # 0. first terms of the starting book that begin this month
        first = pol.index[(pol.status == "pending") & (pol.term_start >= m0) & (pol.term_start < m1)]
        if len(first):
            pol.loc[first, "status"] = "active"
            self._issue(first, "new")

        # 1. expiries -> renewals
        due = pol.index[(pol.status == "active") & (pol.term_end >= m0) & (pol.term_end < m1) & (pol.term_end < end)]
        if len(due):
            old_prem = pd.Series({pid: self.last_annual.get(pid, np.nan) for pid in due})
            pol.loc[due, "tenure_years_at_start"] = pol.loc[due, "tenure_years_at_start"] + pol.loc[due, "term_months"] / 12
            pol.loc[due, "term_no"] = pol.loc[due, "term_no"] + 1
            pol.loc[due, "term_start"] = pol.loc[due, "term_end"]
            pol.loc[due, "term_end"] = [_add_months(d, int(k)) for d, k in
                                        zip(pol.loc[due, "term_start"], pol.loc[due, "term_months"])]
            # whole years of licence and vehicle age accrue on each anniversary
            anniv = [pid for pid in due if pol.loc[pid, "term_no"] * pol.loc[pid, "term_months"] % 12 == 0]
            mask = self.vehicles.policy_id.isin(anniv)
            if mask.any():
                self.vehicles.loc[mask] = self._age(self.vehicles.loc[mask], 1)
            per = {pid: self._persistency(pol.loc[pid, "tenure_years_at_start"]) for pid in due}
            mask = self.vehicles.policy_id.isin(due)
            self.vehicles.loc[mask, "persistency"] = self.vehicles.loc[mask, "policy_id"].map(per)
            veh = self.vehicles[mask]
            new_ann = self._annual(veh, self._versions(veh)).sum(axis=1).groupby(veh.policy_id.values).sum()
            change = (new_ann / old_prem.reindex(new_ann.index)).fillna(1.0) - 1
            # carrier retention is annual; a 6-month renewal keeps its square root
            per_term = self.c.retention ** (pol.loc[new_ann.index, "term_months"].to_numpy() / 12)
            p = per_term * np.exp(-s["price_elasticity"] * np.clip(change.to_numpy() - 0.05, 0, None))
            stay = rng.random(len(p)) < p
            renew = list(new_ann.index[stay])
            lapse = list(new_ann.index[~stay])
            pol.loc[lapse, "status"] = "lapsed"
            pol.loc[lapse, "lapse_date"] = list(pol.loc[lapse, "term_start"])
            if renew:
                self._issue(renew, "renewal")

        # 2. mid-term events on active policies (not on a term's first day)
        active = pol.index[(pol.status == "active") & (pol.term_start < m0)]
        days_in_month = (m1 - m0).days

        def when(ids):
            return pd.Series([m0 + timedelta(days=int(d)) for d in rng.integers(0, days_in_month, len(ids))],
                             index=list(ids))

        def pick(rate, ids):
            return [i for i in ids if rng.random() < rate]

        nonpay = s["cancel_nonpayment"] * np.where(pol.loc[active, "term_no"] == 0,
                                                   s["cancel_nonpayment_first_term_multiplier"], 1.0)
        cancel_np = [i for i, r in zip(active, nonpay) if rng.random() < r]
        rest = [i for i in active if i not in set(cancel_np)]
        cancel_ins = pick(s["cancel_insured"], rest)
        rest = [i for i in rest if i not in set(cancel_ins)]
        adds = pick(s["add_vehicle"], rest)
        rest_set = set(rest) - set(adds)
        nveh = self.vehicles.groupby("policy_id").size()
        removes = [i for i in pick(s["remove_vehicle"], sorted(rest_set)) if nveh.get(i, 0) > 1]
        rest_set -= set(removes)
        moves = pick(s["move"], sorted(rest_set))
        rest_set -= set(moves)
        deds = pick(s["change_deductible"], sorted(rest_set))

        if adds:
            pols, vehs = self._take_pool(len(adds))
            donors = vehs.groupby("pool_policy").head(1).reset_index(drop=True)

            def add(v, adds=adds, donors=donors):
                new_rows = []
                for k, pid in enumerate(adds):
                    mine = v[v.policy_id == pid]
                    row = donors.iloc[k % len(donors)].drop("pool_policy").copy()
                    first = mine.iloc[0]
                    for col in ("rated_driver_id", "years_licensed", "safety_record", "marital", "good_student",
                                "student_away", "good_driver", "mature_driver", "frequency_band", "severity_band",
                                "persistency", "multi_policy", "driver_type", "bi_limit"):
                        row[col] = first[col]
                    n = self.next_vehicle[pid]
                    self.next_vehicle[pid] = n + 1
                    row["policy_id"], row["vehicle_id"], row["excess"] = pid, f"{pid}-V{n}", False
                    new_rows.append(row)
                v = pd.concat([v, pd.DataFrame(new_rows, index=self._labels(len(new_rows)))])
                return _rehouse(v, adds)
            self._endorse(adds, when(adds), add)
        if removes:
            def remove(v, removes=removes):
                last = v[v.policy_id.isin(removes)].groupby("policy_id").tail(1).index
                return _rehouse(v.drop(index=last), removes)
            self._endorse(removes, when(removes), remove)
        if moves:
            pols, _ = self._take_pool(len(moves))
            new_loc = pols.set_index(pd.Index(moves))[["frequency_band", "severity_band"]]

            def move(v, new_loc=new_loc):
                for col in ("frequency_band", "severity_band"):
                    v[col] = v.policy_id.map(new_loc[col]).fillna(v[col])
                return v
            self._endorse(moves, when(moves), move)
        if deds:
            options = self.levels["physical_damage_deductible"]

            def ded(v, options=options):
                pd_ = v.has_Comp.astype(bool)
                v.loc[pd_, "physical_damage_deductible"] = rng.choice(options, size=int(pd_.sum()))
                return v
            self._endorse(deds, when(deds), ded)
        if cancel_np:
            w = when(cancel_np)
            self._cancel(cancel_np, w, "non-payment")
            back = [i for i in cancel_np if rng.random() < s["reinstate_share"]]
            back = [i for i in back if (pol.loc[i, "term_end"] - w[i]).days > 30 and (end - w[i]).days > 30]
            if back:
                rw = pd.Series([w[i] + timedelta(days=int(rng.integers(5, 30))) for i in back], index=back)
                self._reinstate(back, rw)
        if cancel_ins:
            self._cancel(cancel_ins, when(cancel_ins), "insured request")

        # 3. new business up to the growth target, with a seasonal pattern
        inforce = int((pol.status == "active").sum() + ((pol.status == "pending") & (pol.term_start >= m1)).sum())
        target = base_inforce * (1 + self.c.annual_growth) ** ((m + 1) / 12)
        if m >= 12:  # year one is the starting book phasing in
            need = max(0, int(round((target - inforce) * s["seasonality"][m0.month - 1])))
            if need:
                self._new_business(need, m0, days_in_month)

    def _labels(self, n: int) -> range:
        """n new, unused row labels for the vehicle table."""
        first = self._next_label
        self._next_label += n
        return range(first, first + n)

    def _new_business(self, n: int, m0: date, days: int) -> None:
        pols, vehs = self._take_pool(n)
        ids = [f"P{self.next_policy + i:0{self.width}d}" for i in range(n)]
        self.next_policy += n
        idmap = dict(zip(pols.policy_id, ids))
        starts = [m0 + timedelta(days=int(d)) for d in self.rng.integers(0, days, n)]
        terms = sorted(self.c.term_mix)
        tm = self.rng.choice(terms, size=n, p=[self.c.term_mix[k] for k in terms])
        new = pd.DataFrame({"policy_id": ids, "term_no": 0, "term_start": starts, "term_months": tm,
                            "tenure_years_at_start": 0.0, "status": "active", "cancel_date": None,
                            "lapse_date": None})
        new["term_end"] = [_add_months(d, int(k)) for d, k in zip(new.term_start, new.term_months)]
        self.policies = pd.concat([self.policies, new.set_index("policy_id")])
        v = vehs.copy()
        v["policy_id"] = v.pool_policy.map(idmap)
        v["vehicle_id"] = v.policy_id + v.vehicle_id.str.extract(r"(-V\d+)$")[0]
        v["rated_driver_id"] = v.policy_id + v.rated_driver_id.str.extract(r"(-D\d+)$")[0]
        v["persistency"] = "Less than 3 years"
        v.index = self._labels(len(v))
        self.vehicles = pd.concat([self.vehicles, v.drop(columns=["pool_policy"])])
        for pid, k in v.groupby("policy_id").size().items():
            self.next_vehicle[pid] = k + 1
        self._issue(ids, "new")


def _rehouse(v: pd.DataFrame, pids) -> pd.DataFrame:
    """Recompute the household level (vehicles_drivers) after a vehicle is added or removed."""
    mask = v.policy_id.isin(pids)
    counts = v[mask].groupby("policy_id").size()
    drivers = v[mask].groupby("policy_id").household.first().str.split("_").str[1].astype(int)
    level = {p: f"{min(counts[p], 6)}_{min(drivers[p], 6)}" for p in counts.index}
    v.loc[mask, "household"] = v.loc[mask, "policy_id"].map(level)
    return v


# ---- outputs and checks -----------------------------------------------------------

def summarise(life: Lifecycle, freq: str = "Y") -> pd.DataFrame:
    """Written and earned premium and exposures (car-years) by calendar period and coverage."""
    t = life.transactions
    eff = pd.to_datetime(t.eff_date)
    exp = pd.to_datetime(t.exp_date)
    booked = pd.to_datetime(t.txn_date)
    span = (exp - eff).dt.days.clip(lower=1).to_numpy(float)
    exposure_sign = _exposure_sign(t)
    years = range(min(booked.dt.year), max(exp.dt.year) + 1)
    if freq == "Y":
        edges = [pd.Timestamp(y, 1, 1) for y in list(years) + [max(years) + 1]]
    else:
        edges = list(pd.date_range(pd.Timestamp(min(years), 1, 1), pd.Timestamp(max(years) + 1, 1, 1), freq="QS"))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        lo = np.maximum(eff.to_numpy(), np.datetime64(a))
        hi = np.minimum(exp.to_numpy(), np.datetime64(b))
        frac = np.clip((hi - lo).astype("timedelta64[D]").astype(float), 0, None) / span
        in_period = (booked >= a) & (booked < b)
        row = {"period_start": a.date()}
        for cov in life.coverages:
            w = t[f"written_{cov}"].to_numpy(float)
            row[f"written_premium_{cov}"] = round(float(w[in_period].sum()), 2)
            row[f"earned_premium_{cov}"] = round(float((w * frac).sum()), 2)
            has = t[f"has_{cov}"].astype(bool).to_numpy()
            car_years = span / 365.0 * exposure_sign * has
            row[f"written_exposure_{cov}"] = round(float(car_years[in_period].sum()), 2)
            row[f"earned_exposure_{cov}"] = round(float((car_years * frac).sum()), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _exposure_sign(t: pd.DataFrame) -> np.ndarray:
    """+1 when a vehicle comes on cover, -1 when it goes off, 0 for a change that keeps it on cover."""
    kind = t.txn_type.to_numpy()
    removed = t.removed.fillna(False).astype(bool).to_numpy()
    added = (kind == "endorsement") & t.added.fillna(False).astype(bool).to_numpy()
    sign = np.select([np.isin(kind, ["new", "renewal", "reinstatement"]), kind == "cancellation",
                      (kind == "endorsement") & removed, added], [1.0, -1.0, -1.0, 1.0], 0.0)
    return sign


def tie_out(life: Lifecycle, manuals: list[Manual], sample: int = 5000, seed: int = 0) -> dict:
    """Re-rate a sample of rows on their manual version: annual premium must match to the cent."""
    t = life.transactions
    rows = t[~t.removed.fillna(False).astype(bool) & (t.txn_type != "cancellation")]
    rows = rows.sample(min(sample, len(rows)), random_state=seed)
    bad = 0
    for v, g in rows.groupby("manual_version"):
        re = rate_vehicles(manuals[int(v)], g.astype({"physical_damage_deductible": object}))
        for cov in life.coverages:
            bad += int((np.abs(re[cov].to_numpy() - g[f"annual_{cov}"].to_numpy()) > 0.005).sum())
    return {"rows_checked": len(rows), "cells_differing": bad}


def checks(life: Lifecycle, manuals: list[Manual], end: date) -> dict:
    t, terms = life.transactions, life.terms
    written = {cov: round(float(t[f"written_{cov}"].sum()), 2) for cov in life.coverages}
    by_year = summarise(life, "Y")
    return {
        "transactions": int(len(t)),
        "by_type": t.txn_type.value_counts().to_dict(),
        "policies_ever": int(t.policy_id.nunique()),
        "terms": int(len(terms)),
        "renewal_rate": round(float((terms.kind == "renewal").sum()
                                    / max(1, (terms.kind == "renewal").sum() + (life.policies.status == "lapsed").sum())), 4),
        "policies_by_status_at_end": life.policies.status.value_counts().to_dict(),
        "written_premium_total": round(sum(written.values()), 2),
        "written_premium_by_year_sums_to_total": bool(
            abs(by_year[[c for c in by_year if c.startswith("written_premium_")]].to_numpy().sum()
                - sum(written.values())) < 1.0),
        "tie_out": tie_out(life, manuals),
    }


def simulate(carrier: CarrierConfig, t: LineTemplate, book: Book | None = None,
             manuals: list[Manual] | None = None) -> Lifecycle:
    book = book if book is not None else draw_book(carrier, t)
    if manuals is None:
        manuals, _ = build_history(carrier, t, book)
    return _Sim(carrier, t, book, manuals).run()


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("python -m ferguson_ratemaking.synth.lifecycle <carrier.json or name> <output folder>")
    carrier, template = load_carrier(argv[1])
    life = simulate(carrier, template)
    life.write(argv[2])
    print(json.dumps(life.checks, indent=1, default=str))
    print(summarise(life, "Y").filter(regex="period|premium_BI|exposure_BI").to_string(index=False))


if __name__ == "__main__":
    main(sys.argv)
