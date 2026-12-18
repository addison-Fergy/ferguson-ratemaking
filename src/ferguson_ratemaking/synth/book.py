"""Generator step 2: draw the starting book.

Produces the carrier's in-force book on the first day of history: one row per
policy, per driver and per vehicle, with every rating characteristic filled in.

How (data model doc, section 4.5, step 2):

1. **Draw a pool** three times the size of the book. Each policy gets a
   household (drivers x vehicles, from the filed household mix) and two latent
   normal scores: how established the household is and how dense its location
   is. Each driver gets an experience score tied to the household's; each
   vehicle its own vehicle-age score.
2. **Gaussian copula.** Every rating variable is a weighted sum of those
   scores plus its own noise (the template's ``loadings``), turned into a level
   by the variable's target mix. So each variable keeps its own spread while
   related variables move together (young drivers have more points, older
   cars carry higher deductibles, dense locations sit in high bands).
3. **Calibrate by iterative proportional updating (IPU).** The filed mix is
   per rated vehicle, but households own several vehicles and drivers, so the
   pool's per-vehicle mix drifts. IPU reweights whole households until every
   checked variable's per-vehicle mix matches the filed one (Ye et al. 2009,
   the household version of iterative proportional fitting).
4. **Select** the book from the pool with inclusion probability proportional
   to weight (no household used twice), then give it IDs and start dates.

``check_mix`` compares the book with the targets (total variation distance
against a threshold set by the sampling noise expected for the book's size).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr

from .config import CarrierConfig, LineTemplate, Variable, load_carrier

STEP = 2  # random stream for this step: (seed, STEP), so later steps never shift this one


@dataclass
class Book:
    policies: pd.DataFrame
    drivers: pd.DataFrame
    vehicles: pd.DataFrame
    calibration: dict

    def write(self, folder: str | Path, carrier: CarrierConfig | None = None) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.policies.to_csv(out / "book_policies.csv", index=False)
        self.drivers.to_csv(out / "book_drivers.csv", index=False)
        self.vehicles.to_csv(out / "book_vehicles.csv", index=False)
        (out / "book_calibration.json").write_text(json.dumps(self.calibration, indent=1, default=float) + "\n")
        if carrier is not None:
            (out / "carrier.json").write_text(carrier.to_json())


# ---- copula pieces -----------------------------------------------------------

def _latent(rng, factors: dict[str, np.ndarray], loadings: dict[str, float], n: int) -> np.ndarray:
    z = np.zeros(n)
    for f, w in loadings.items():
        z += w * factors[f]
    resid = max(0.0, 1.0 - sum(w * w for w in loadings.values()))
    return z + np.sqrt(resid) * rng.standard_normal(n)


def _to_levels(z: np.ndarray, v: Variable) -> np.ndarray:
    """Map a standard normal score to levels: low score -> first level in ``order``."""
    share = dict(zip(v.levels, v.target))
    cum = np.cumsum([share[lv] for lv in v.order])
    cum[-1] = 1.0
    idx = np.searchsorted(cum, ndtr(z), side="right").clip(max=len(v.order) - 1)
    return np.asarray(v.order, dtype=object)[idx]


def _points(level: str) -> int:
    return int(level.split("_")[0].lstrip(">="))


def _driver_type(kind: str, years: str) -> str:
    return f"{kind}_{min(int(years.rstrip('+')), 9)} Years"


# ---- pool -----------------------------------------------------------------------

def _draw_pool(t: LineTemplate, n_policies: int, rng: np.random.Generator):
    hh = t.household["levels"]
    p = np.array([h["vehicle_share"] / h["vehicles"] for h in hh])
    pick = rng.choice(len(hh), size=n_policies, p=p / p.sum())
    n_drv = np.array([hh[i]["drivers"] for i in pick])
    n_veh = np.array([hh[i]["vehicles"] for i in pick])

    pol = pd.DataFrame({"pool_id": np.arange(n_policies), "drivers": n_drv, "vehicles": n_veh})
    pol_f = {"household_age": rng.standard_normal(n_policies), "location": rng.standard_normal(n_policies)}

    drv = pd.DataFrame({"pool_id": np.repeat(pol.pool_id.values, n_drv)})
    drv["driver_no"] = drv.groupby("pool_id").cumcount()
    ha = pol_f["household_age"][drv.pool_id.values]
    experience = 0.8 * ha + 0.6 * rng.standard_normal(len(drv))
    drv_f = {"household_age": ha, "location": pol_f["location"][drv.pool_id.values], "experience": experience}

    by_unit = {u: [v for v in t.variables if v.unit == u] for u in t.units}
    for v in by_unit["policy"]:
        pol[v.name] = _to_levels(_latent(rng, pol_f, v.loadings, len(pol)), v)
    for v in by_unit["driver"]:
        if v.eligible:
            ok = drv.years_licensed.map(lambda s: int(s.rstrip("+"))).values <= v.eligible["years_licensed_max"]
            yes = dict(zip(v.levels, v.target)).get("Y", 0.0)
            prob = min(1.0, yes * len(drv) / max(ok.sum(), 1))
            drv[v.name] = np.where(ok & (rng.random(len(drv)) < prob), "Y", "N")
        else:
            drv[v.name] = _to_levels(_latent(rng, drv_f, v.loadings, len(drv)), v)
    # a clean record "for 5+ years" needs 5+ years licensed (4 for "4-5yr")
    yl = drv.years_licensed.map(lambda s: int(s.rstrip("+"))).values
    sr = drv.safety_record.values
    drv["safety_record"] = np.where(((sr == "0_5+ yr") & (yl < 5)) | ((sr == "0_4-5yr") & (yl < 4)), "0_0", sr)
    drv["good_driver"] = np.where(
        (drv.safety_record.map(_points) <= 1) & (drv.years_licensed.map(lambda s: int(s.rstrip("+"))) >= 3), "Y", "N")
    drv["mature_driver"] = "N"
    drv["_experience"] = experience

    # Vehicles and who is rated on each: drivers in order of experience take
    # vehicles in turn; vehicles beyond the driver count are Excess (rated on
    # the principal driver's record); when drivers outnumber vehicles, the least
    # experienced extra driver is rated as occasional on the last vehicle if less
    # experienced than its principal (thinned to the filed occasional share).
    veh = pd.DataFrame({"pool_id": np.repeat(pol.pool_id.values, n_veh)})
    veh["vehicle_no"] = veh.groupby("pool_id").cumcount()
    drv = drv.sort_values(["pool_id", "_experience"], ascending=[True, False]).reset_index(drop=True)
    drv["rank"] = drv.groupby("pool_id").cumcount()
    first = drv.groupby("pool_id").head(1).set_index("pool_id")
    youngest = drv.groupby("pool_id").tail(1).set_index("pool_id")

    d_of = n_drv[veh.pool_id.values]
    v_of = n_veh[veh.pool_id.values]
    excess = veh.vehicle_no.values >= d_of
    veh["excess"] = excess
    rank = np.where(excess, 0, veh.vehicle_no.values)
    key = pd.MultiIndex.from_arrays([veh.pool_id.values, rank])
    rated = drv.set_index(["pool_id", "rank"]).loc[key].reset_index(drop=True)
    occ = (d_of > v_of) & (veh.vehicle_no.values == v_of - 1)
    y = youngest.loc[veh.pool_id.values].reset_index(drop=True)
    occ &= (y._experience.values < rated._experience.values)
    # thin the candidates so occasional ratings match the filed share
    want = t.raw.get("reference_shares", {}).get("occasional_driver")
    if want is not None and occ.sum() > 0:
        keep = min(1.0, want * (~excess).sum() / occ.sum())
        occ &= rng.random(len(occ)) < keep
    rated.loc[occ] = y.loc[occ, rated.columns].values
    veh["rated_driver_no"] = rated.driver_no.values
    veh["driver_kind"] = np.where(excess, "Excess", np.where(occ, "O", "P"))
    for v in by_unit["driver"]:
        veh[v.name] = rated[v.name].values
    veh["good_driver"] = rated.good_driver.values
    veh["mature_driver"] = rated.mature_driver.values
    veh["marital"] = np.where(excess, "Excess", veh.marital)
    veh["driver_type"] = [("Excess" if k == "Excess" else _driver_type(k, yl))
                          for k, yl in zip(veh.driver_kind, veh.years_licensed)]
    for v in by_unit["policy"]:
        veh[v.name] = pol[v.name].values[veh.pool_id.values]
    # household rating level, vehicles_drivers as AIG's manual keys it (capped at 6)
    veh["household"] = [f"{min(a, 6)}_{min(b, 6)}" for a, b in zip(v_of, d_of)]

    veh_f = {"household_age": pol_f["household_age"][veh.pool_id.values],
             "location": pol_f["location"][veh.pool_id.values],
             "experience": rated._experience.values}
    ordered = sorted(by_unit["vehicle"], key=lambda v: v.name != "vehicle_age")  # vehicle_age first
    for v in ordered:
        z = _latent(rng, veh_f, v.loadings, len(veh))
        if v.name == "vehicle_age":
            veh_f["vehicle_age"] = z
        veh[v.name] = _to_levels(z, v)

    # Coverages: liability always; MP and UM by take-up; comprehensive less
    # often on old cars; collision only with comprehensive.
    take = {c["code"]: c["take_up"] for c in t.coverages}
    for code in ("BI", "PD", "MP", "UM"):
        veh[f"has_{code}"] = rng.random(len(veh)) < take[code]
    comp_z = -0.5 * veh_f["vehicle_age"] + np.sqrt(0.75) * rng.standard_normal(len(veh))
    veh["has_Comp"] = ndtr(comp_z) > 1 - take["Comp"]
    veh["has_Coll"] = veh.has_Comp & (rng.random(len(veh)) < take["Coll"] / take["Comp"])
    veh.loc[~veh.has_Comp, "physical_damage_deductible"] = None
    return pol, drv.drop(columns=["rank"]), veh


# ---- calibration (IPU) -------------------------------------------------------

def _constraints(t: LineTemplate, veh: pd.DataFrame, n_pol: int):
    cols, rows, vals, meta = [], [], [], []
    j = 0
    for name in t.targets_checked:
        v = t.variable(name)
        sub = veh[veh.marital != "Excess"] if name == "marital" else veh
        for lv, share in zip(v.levels, v.target):
            hit = sub.pool_id.values[sub[name].values == lv]
            if len(hit) == 0 or share <= 0:
                continue
            ids, counts = np.unique(hit, return_counts=True)
            rows.append(ids); vals.append(counts); cols.append(np.full(len(ids), j))
            meta.append((name, lv, share))
            j += 1
    a = sparse.csc_matrix((np.concatenate(vals).astype(float), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_pol, j))
    return a, meta


def ipu(a: sparse.csc_matrix, meta, w: np.ndarray, max_iter: int = 300, tol: float = 1e-4,
        bounds: tuple[float, float] = (0.1, 10.0)) -> tuple[np.ndarray, dict]:
    """Iterative proportional updating on household weights.

    ``a[h, j]`` counts household h's rated units at constraint j (variable, level).
    Targets are shares within each variable, so the per-variable total floats
    with the weights. Weights stay within ``bounds`` x their starting value.
    """
    groups: dict[str, list[int]] = {}
    for j, (name, _, _) in enumerate(meta):
        groups.setdefault(name, []).append(j)
    share = np.array([m[2] for m in meta])
    lo, hi = bounds[0] * w, bounds[1] * w
    w = w.copy()
    # units each household contributes to each variable (fixed), so a
    # variable's weighted total is one dot product
    n_g = {g: np.asarray(a[:, js].sum(axis=1)).ravel() for g, js in groups.items()}
    gap = np.inf
    for it in range(1, max_iter + 1):
        for g, js in groups.items():
            tgt = share[js] / share[js].sum()
            for j, s in zip(js, tgt):
                r = a.indices[a.indptr[j]:a.indptr[j + 1]]
                cur = float(a.data[a.indptr[j]:a.indptr[j + 1]] @ w[r])
                if cur > 0:
                    w[r] = np.clip(w[r] * (s * float(n_g[g] @ w) / cur), lo[r], hi[r])
        got = a.T @ w
        gap = 0.0
        for js in groups.values():
            tgt = share[js] / share[js].sum()
            gap = max(gap, float(np.max(np.abs(got[js] / got[js].sum() - tgt))))
        if gap < tol:
            break
    return w, {"iterations": it, "max_share_gap": gap, "weight_bounds": list(bounds)}


def _select(w: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Pick exactly n households, each at most once, with inclusion probability proportional to weight."""
    pi = np.zeros_like(w)
    free = np.ones(len(w), bool)
    left = n
    while True:
        pi[free] = left * w[free] / w[free].sum()
        over = free & (pi >= 1)
        if not over.any():
            break
        pi[over] = 1.0
        free &= ~over
        left = n - int((~free).sum())
    take = rng.random(len(w)) < pi
    k = int(take.sum())
    if k > n:
        take[rng.choice(np.flatnonzero(take), k - n, replace=False)] = False
    elif k < n:
        rest = np.flatnonzero(~take)
        take[rng.choice(rest, n - k, replace=False, p=pi[rest] / pi[rest].sum())] = True
    return np.flatnonzero(take)


# ---- the step ------------------------------------------------------------------

def draw_book(carrier: CarrierConfig, template: LineTemplate, pool_factor: int = 3) -> Book:
    rng = np.random.default_rng([carrier.seed, STEP])
    n = carrier.policies
    pol, drv, veh = _draw_pool(template, pool_factor * n, rng)

    a, meta = _constraints(template, veh, len(pol))
    w, info = ipu(a, meta, np.ones(len(pol)))
    chosen = _select(w, n, rng)
    info.update({"pool_policies": len(pol), "book_policies": n, "constraints": len(meta),
                 "method": "Gaussian copula + IPU (Ye et al. 2009) + proportional-to-weight selection"})

    keep = pol.iloc[chosen].copy()
    order = rng.permutation(len(keep))
    keep = keep.iloc[order].reset_index(drop=True)
    width = max(7, len(str(n)))
    keep["policy_id"] = [f"P{i + 1:0{width}d}" for i in range(len(keep))]
    keep["effective_date"] = [carrier.history_start + timedelta(days=int(d)) for d in rng.integers(0, 365, len(keep))]
    terms = sorted(carrier.term_mix)
    keep["term_months"] = rng.choice(terms, size=len(keep), p=[carrier.term_mix[m] for m in terms])
    ids = keep.set_index("pool_id").policy_id

    d = drv[drv.pool_id.isin(ids.index)].copy()
    d["policy_id"] = d.pool_id.map(ids)
    d["driver_id"] = d.policy_id + "-D" + (d.driver_no + 1).astype(str)
    d = d.sort_values(["policy_id", "driver_id"])
    v = veh[veh.pool_id.isin(ids.index)].copy()
    v["policy_id"] = v.pool_id.map(ids)
    v["vehicle_id"] = v.policy_id + "-V" + (v.vehicle_no + 1).astype(str)
    v["rated_driver_id"] = v.policy_id + "-D" + (v.rated_driver_no + 1).astype(str)
    v = v.sort_values(["policy_id", "vehicle_id"])

    policy_cols = ["policy_id", "effective_date", "term_months", "drivers", "vehicles"] + \
        [x.name for x in template.variables if x.unit == "policy"]
    driver_cols = ["policy_id", "driver_id"] + [x.name for x in template.variables if x.unit == "driver"] + \
        ["good_driver", "mature_driver"]
    vehicle_cols = ["policy_id", "vehicle_id", "rated_driver_id", "driver_type", "excess", "household"] + \
        [x.name for x in template.variables if x.unit in ("driver", "vehicle")] + \
        ["good_driver", "mature_driver"] + [x.name for x in template.variables if x.unit == "policy"] + \
        [f"has_{c['code']}" for c in template.coverages]
    vehicle_cols = list(dict.fromkeys(vehicle_cols))
    return Book(keep.sort_values("policy_id")[policy_cols].reset_index(drop=True),
                d[driver_cols].reset_index(drop=True), v[vehicle_cols].reset_index(drop=True), info)


# ---- check ---------------------------------------------------------------------

def check_mix(book: Book, template: LineTemplate) -> pd.DataFrame:
    """Total variation distance of each checked variable's per-vehicle mix from its target.

    Pass mark: 0.01 plus twice the distance expected from sampling noise alone
    for a book of this many policies (vehicles in a household are not
    independent, so policies, not vehicles, set the noise).
    """
    rows = []
    n = len(book.policies)
    for name in template.targets_checked:
        v = template.variable(name)
        col = book.vehicles[name]
        if name == "marital":
            col = col[col != "Excess"]
        got = col.value_counts(normalize=True)
        p = np.array(v.target)
        q = np.array([got.get(lv, 0.0) for lv in v.levels])
        tvd = 0.5 * float(np.abs(p - q).sum() + max(0.0, 1 - q.sum()))
        expected = 0.5 * float(np.sum(np.sqrt(2 * p * (1 - p) / (np.pi * n))))
        limit = 0.01 + 2 * expected
        rows.append({"variable": name, "levels": len(v.levels), "tvd": round(tvd, 4),
                     "noise_expected": round(expected, 4), "pass_mark": round(limit, 4), "pass": tvd <= limit})
    return pd.DataFrame(rows)


def facts(book: Book, template: LineTemplate) -> dict:
    veh = book.vehicles
    return {
        "policies": len(book.policies),
        "drivers": len(book.drivers),
        "vehicles": len(veh),
        "vehicles_per_policy": round(len(veh) / len(book.policies), 3),
        "excess_vehicle_share": round(float(veh.excess.mean()), 4),
        "excess_vehicle_share_calcas": template.raw.get("reference_shares", {}).get("excess_vehicle"),
        "excess_vehicle_share_aig": template.raw.get("reference_shares", {}).get("excess_vehicle_aig"),
        "good_driver_share": round(float((veh.good_driver == "Y").mean()), 4),
        "good_driver_share_aig": template.raw.get("reference_shares", {}).get("good_driver"),
        "coverage_take_up": {c["code"]: round(float(veh[f"has_{c['code']}"].mean()), 4) for c in template.coverages},
    }


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("python -m ferguson_ratemaking.synth.book <carrier.json or name> <output folder>")
    carrier, template = load_carrier(argv[1])
    book = draw_book(carrier, template)
    book.calibration["check"] = check_mix(book, template).to_dict(orient="records")
    book.calibration["facts"] = facts(book, template)
    book.write(argv[2], carrier)
    print(pd.DataFrame(book.calibration["check"]).to_string(index=False))
    print(json.dumps(book.calibration["facts"], indent=1))


if __name__ == "__main__":
    main(sys.argv)
