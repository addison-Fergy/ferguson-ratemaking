"""Generator step 5: the hidden true risk, and every claim it produces.

The carrier never sees this model. It is the "truth" the answer key (step 10)
scores against: what each vehicle really costs, which the manual gets wrong,
and how claim costs really moved over time.

How (data model doc, section 4.5, step 5):

* **Exposure.** The step 4 transactions are cut into pieces of cover: one
  piece per vehicle from each transaction to the next one (or the term's end),
  split at each 1 January so every piece sits in one accident year. A
  cancellation or a removed vehicle ends cover; a reinstatement restarts it.
  The pieces add back to the earned car-years of step 4.
* **True relativities.** Each vehicle's true cost relative to the base is the
  current manual's relativities with a few planted gaps (``true_gaps`` in the
  template: young drivers, low mileage, the best and worst territory bands).
  The severity band acts on claim size; every other factor on claim count.
  Statutory and limit/deductible factors do not enter: limits and deductibles
  act on each claim directly.
* **Trend.** Frequency and severity follow California's own path from ISO
  Fast Track (2017-2023 from a public CSAA filing; BI and PD to 2025 Q1 from
  Wawanesa's): the 2020-21 drop in claim
  frequency, the 2021-23 jump in severity. Past the data, frequency carries on at
  its last two-year trend (held within plus or minus 3% a year) and severity
  follows its CPI component plus the series' own excess over CPI since 2019.
* **Levels.** Paid severity at the base date (mid latest year) is the Fast
  Track level for that date; the ground-up lognormal mean is solved so that,
  after this book's deductibles and limits, the paid severity hits it. The
  base frequency is then solved so the expected loss and DCC ratio at current
  rates for the latest accident year hits the template's target.
* **Claims.** Ground-up claim counts are Poisson with a gamma household effect
  (mean 1), accident dates uniform over the piece of cover; sizes are
  lognormal. A claim under the deductible is never reported. The paid amount
  is capped at the limit. DCC is a share of loss with noise. Comprehensive
  catastrophe events hit in-force vehicles in the named bands on one day.

Outputs: one row per claim at its ultimate value (step 6 develops it), the
true expected counts and losses by accident year and coverage (with on-level
premium, for the answer key), the trend indices and the true model.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .book import Book, draw_book
from .config import CarrierConfig, LineTemplate, load_carrier
from .lifecycle import Lifecycle, _exposure_sign, simulate
from .manual import Manual, build_history, rate_vehicles

STEP = 5
DATA = Path(__file__).parent / "data"
PHYSICAL = ("Comp", "Coll")
NOT_RISK = {"good_driver", "limit_or_deductible"}  # statutory, or acted on claim by claim


def _days(x) -> np.ndarray:
    """Days since 1970 as floats, whatever the datetime unit."""
    return np.asarray(pd.DatetimeIndex(np.atleast_1d(np.asarray(x, "datetime64[ns]"))).values
                      .astype("datetime64[D]").astype(float))


def _year_frac(a, b) -> np.ndarray:
    return (np.asarray(b, "datetime64[D]") - np.asarray(a, "datetime64[D]")).astype(float) / 365.0


# --------------------------------------------------------------------------- exposure

def exposure_pieces(life: Lifecycle, end: date) -> pd.DataFrame:
    """Pieces of cover: one row per vehicle, transaction and accident year."""
    t = life.transactions.copy()
    t["_sign"] = _exposure_sign(t)
    t["start"] = pd.to_datetime(t.eff_date)
    t["stop"] = pd.to_datetime(t.exp_date)
    t = t.sort_values(["vehicle_id", "start", "txn_id"], kind="stable")
    nxt = t.groupby("vehicle_id", sort=False).start.shift(-1)
    nxt = nxt.fillna(t.stop)
    t["stop"] = t.stop.mask(nxt < t.stop, nxt).clip(upper=pd.Timestamp(end) + pd.Timedelta(days=1))
    t = t[(t._sign >= 0) & (t.stop > t.start)].drop(columns="_sign")
    pieces = []
    for y in range(t.start.dt.year.min(), t.stop.dt.year.max() + 1):
        lo, hi = pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1)
        part = t[(t.start < hi) & (t.stop > lo)].copy()
        part["start"] = part.start.clip(lower=lo)
        part["stop"] = part.stop.clip(upper=hi)
        part["accident_year"] = y
        pieces.append(part)
    out = pd.concat(pieces, ignore_index=True)
    out["car_years"] = _year_frac(out.start, out.stop)
    return out


# --------------------------------------------------------------------------- trend

def _iso() -> pd.DataFrame:
    iso = pd.read_csv(DATA / "iso_fast_track_ca.csv", comment="#")
    q = iso.quarter_ending.str.extract(r"(\d{4})Q(\d)").astype(int)
    iso["mid"] = pd.to_datetime([date(y, 3 * k - 1, 15) for y, k in zip(q[0], q[1])])
    return iso


def _cpi() -> pd.DataFrame:
    cpi = pd.read_csv(DATA / "cpi_monthly.csv", comment="#", parse_dates=["month"])
    return cpi.set_index("month")


def trend_indices(rsk: dict, start: date, end: date) -> pd.DataFrame:
    """Monthly true frequency (per car-year) and paid severity paths by coverage, in levels.

    Fast Track is smoothed over four quarters (it is seasonal, Comp most of all),
    then interpolated to months and extended past 2023 as the module docstring says.
    """
    iso = _iso()
    cpi = _cpi()
    months = pd.date_range(pd.Timestamp(start.year, 1, 1), pd.Timestamp(end.year + 1, 1, 1), freq="MS") \
        + pd.Timedelta(days=14)
    out = pd.DataFrame(index=months)
    for cov, src in rsk["trend_source"].items():
        if cov == "source":
            continue
        fcol, scol = f"{src}_frequency_per_100", f"{src}_severity"
        sub = iso[["quarter_ending", "mid", fcol, scol]].dropna().reset_index(drop=True)  # series end at different dates
        f = sub[fcol].rolling(4, center=True, min_periods=2).mean() / 100
        s = sub[scol].rolling(4, center=True, min_periods=2).mean()
        if cov in rsk["paid_severity_2023q4"]:
            s = s * rsk["paid_severity_2023q4"][cov] / float(s[sub.quarter_ending == "2023Q4"].iloc[0])
        x = _days(sub.mid)
        m = _days(months)
        fl = np.exp(np.interp(m, x, np.log(f.to_numpy())))
        sl = np.exp(np.interp(m, x, np.log(s.to_numpy())))
        # past the data: frequency at its last two-year trend, severity at CPI plus excess
        yrs = (m - x[-1]) / 365.0
        tail = (x >= x[-1] - 2 * 365.25)
        g_f = np.polyfit((x[tail] - x[-1]) / 365.0, np.log(f[tail].to_numpy()), 1)[0]
        g_f = float(np.clip(g_f, np.log(0.97), np.log(1.03)))
        comp = cpi[rsk["severity_cpi"][cov]].dropna()  # BLS published no October 2025 CPI
        cx = _days(comp.index)
        cpi_at = np.interp(m, cx, comp.to_numpy())
        cpi_last = float(np.interp(x[-1], cx, comp.to_numpy()))
        first19 = int(np.argmax(sub.mid.dt.year.to_numpy() >= 2019))
        span = (x[-1] - x[first19]) / 365.0
        cpi_19 = float(np.interp(x[first19], cx, comp.to_numpy()))
        excess = (np.log(s.iloc[-1] / s.iloc[first19]) - np.log(cpi_last / cpi_19)) / span
        excess = float(np.clip(excess, 0.0, np.log(1.05)))
        after = yrs > 0
        fl[after] = f.iloc[-1] * np.exp(g_f * yrs[after])
        sl[after] = s.iloc[-1] * (cpi_at[after] / cpi_last) * np.exp(excess * yrs[after])
        out[f"frequency_{cov}"] = fl
        out[f"severity_{cov}"] = sl
    out.index.name = "month"
    return out


def _at(index: pd.DataFrame, col: str, when) -> np.ndarray:
    return np.interp(_days(when), _days(index.index), index[col].to_numpy())


# --------------------------------------------------------------------------- true relativities

def true_tables(manual: Manual, rsk: dict) -> dict:
    """factor -> coverage -> level -> true relativity (current manual times the planted gaps)."""
    tabs = {name: {cov: dict(levels) for cov, levels in per.items()}
            for name, per in manual.tables.items() if name not in NOT_RISK}
    for gap in rsk["true_gaps"]:
        for cov in gap["coverages"]:
            tab = tabs[gap["table"]][cov]
            for lv in gap["levels"]:
                tab[lv] = round(tab[lv] * gap["factor"], 6)
    return tabs


def _relativity(pieces: pd.DataFrame, tabs: dict, cov: str, names) -> np.ndarray:
    r = np.ones(len(pieces))
    for name in names:
        tab = tabs[name].get(cov)
        if tab:
            r *= pieces[name].astype(str).map(tab).fillna(1.0).to_numpy(float)
    return r


# --------------------------------------------------------------------------- layers

def _lognormal(mean, cv):
    s2 = np.log1p(cv ** 2)
    return np.log(mean) - s2 / 2, np.sqrt(s2)


def _lev(u, mu, s):
    """E[min(X, u)] for lognormal X; u may be inf."""
    u = np.asarray(u, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lu = np.log(np.where(u > 0, u, 1.0))
        full = np.exp(mu + s * s / 2)
        part = full * ndtr((lu - mu - s * s) / s) + u * (1 - ndtr((lu - mu) / s))
    return np.where(np.isinf(u), full, np.where(u > 0, part, 0.0))


def _layer(d, u, mu, s):
    """Expected paid per ground-up claim, and the probability a claim pays, for the layer u xs d."""
    paid = _lev(d + u, mu, s) - _lev(d, mu, s)
    pays = np.where(np.asarray(d) > 0, 1 - ndtr((np.log(np.maximum(d, 1e-9)) - mu) / s), 1.0)
    return paid, pays


def _limits(pieces: pd.DataFrame, rsk: dict, cov: str) -> tuple[np.ndarray, np.ndarray]:
    n = len(pieces)
    lim = rsk["limits"]
    if cov in PHYSICAL:
        return pieces.physical_damage_deductible.astype(float).to_numpy(), np.full(n, np.inf)
    if cov == "MP":
        return np.zeros(n), np.full(n, float(lim["MP"]))
    return np.zeros(n), pieces.bi_limit.astype(str).map(lim[cov]).to_numpy(float)


# --------------------------------------------------------------------------- the model

@dataclass
class TrueRisk:
    tables: dict
    base_frequency: dict      # ground-up claims per car-year at the base date, relativity 1
    severity_mean: dict       # ground-up mean at the base date, relativity 1
    severity_cv: dict
    paid_severity_target: dict
    index: pd.DataFrame
    settings: dict

    def to_dict(self) -> dict:
        return {"base_date": self.settings["base_date"], "base_frequency": self.base_frequency,
                "ground_up_severity_mean": self.severity_mean, "severity_cv": self.severity_cv,
                "paid_severity_target_at_base_date": self.paid_severity_target,
                "true_gaps": self.settings["true_gaps"], "cat_events": self.settings["cat_events"],
                "dcc_ratio": self.settings["dcc_ratio"]["values"],
                "loss_and_dcc_ratio_targets": self.settings["loss_and_dcc_ratio_targets"]["values"],
                "true_relativities": self.tables}


@dataclass
class Claims:
    claims: pd.DataFrame
    expected: pd.DataFrame        # by accident year and coverage
    truth: TrueRisk
    checks: dict

    def write(self, folder: str | Path) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        self.claims.to_csv(out / "claims_ultimate.csv", index=False)
        self.expected.to_csv(out / "true_expected_by_accident_year.csv", index=False)
        self.truth.index.to_csv(out / "true_trend_index.csv")
        (out / "true_risk.json").write_text(json.dumps(self.truth.to_dict(), indent=1))
        (out / "claims_checks.json").write_text(json.dumps(self.checks, indent=1, default=str))


def _expected(pieces: pd.DataFrame, cov: str, rsk: dict, tabs: dict, index: pd.DataFrame,
              freq_names, base_f: float, sev_mean: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ground-up claim rate, lognormal mu, and expected paid per claim / pay probability, per piece."""
    cv = rsk["severity_cv"]["values"][cov]
    mid = pieces.start + (pieces.stop - pieces.start) / 2
    has = pieces[f"has_{cov}"].astype(bool).to_numpy()
    base = pd.Timestamp(rsk["base_date"])
    f_idx = _at(index, f"frequency_{cov}", mid) / _at(index, f"frequency_{cov}", [base])[0]
    s_idx = _at(index, f"severity_{cov}", mid) / _at(index, f"severity_{cov}", [base])[0]
    lam = base_f * _relativity(pieces, tabs, cov, freq_names) * f_idx * has
    mean = sev_mean * _relativity(pieces, tabs, cov, ["severity_band"]) * s_idx
    mu, s = _lognormal(mean, cv)
    d, u = _limits(pieces, rsk, cov)
    paid, pays = _layer(d, u, mu, s)
    return lam, mu, paid, pays


def build_truth(t: LineTemplate, manual: Manual, pieces: pd.DataFrame, onlevel: pd.DataFrame,
                start: date, end: date) -> TrueRisk:
    rsk = t.raw["risk"]
    tabs = true_tables(manual, rsk)
    index = trend_indices(rsk, start, end)
    freq_names = [n for n in manual.rating_order if n in tabs and n != "severity_band"]
    latest = pieces.accident_year.to_numpy() == end.year
    base = pd.Timestamp(rsk["base_date"])
    base_f, sev_mean, target_sev = {}, {}, {}
    for cov in onlevel.columns:
        target_sev[cov] = round(float(_at(index, f"severity_{cov}", [base])[0]), 2)
        p = pieces[latest]
        w_ok = p[f"has_{cov}"].astype(bool).to_numpy()

        def paid_sev(m, p=p, cov=cov, w_ok=w_ok):
            lam, _, paid, pays = _expected(p, cov, rsk, tabs, index, freq_names, 1.0, m)
            w = lam * p.car_years.to_numpy() * w_ok
            return (w * paid).sum() / (w * pays).sum()
        lo, hi = target_sev[cov] * 0.2, target_sev[cov] * 20
        for _ in range(80):  # paid severity rises with the ground-up mean
            mid_ = np.sqrt(lo * hi)
            lo, hi = (mid_, hi) if paid_sev(mid_) < target_sev[cov] else (lo, mid_)
        sev_mean[cov] = round(float(np.sqrt(lo * hi)), 2)
        lam, _, paid, _ = _expected(p, cov, rsk, tabs, index, freq_names, 1.0, sev_mean[cov])
        loss = (lam * paid * p.car_years.to_numpy()).sum() * (1 + rsk["dcc_ratio"]["values"][cov])
        prem = (onlevel.loc[p.index, cov] * p.car_years).sum()
        base_f[cov] = round(float(rsk["loss_and_dcc_ratio_targets"]["values"][cov] * prem / loss), 6)
    return TrueRisk(tables=tabs, base_frequency=base_f, severity_mean=sev_mean,
                    severity_cv=dict(rsk["severity_cv"]["values"]), paid_severity_target=target_sev,
                    index=index, settings=rsk)


# --------------------------------------------------------------------------- claims

def draw_claims(carrier: CarrierConfig, t: LineTemplate, life: Lifecycle, manuals: list[Manual],
                end: date | None = None) -> Claims:
    rng = np.random.default_rng([carrier.seed, STEP])
    start = carrier.history_start
    end = end or date(start.year + carrier.years_history - 1, 12, 31)
    current = manuals[-1]
    covs = life.coverages
    pieces = exposure_pieces(life, end)
    onlevel = rate_vehicles(current, pieces)[covs]
    truth = build_truth(t, current, pieces, onlevel, start, end)
    rsk = truth.settings
    freq_names = [n for n in current.rating_order if n in truth.tables and n != "severity_band"]

    pols = pieces.policy_id.unique()
    k = rsk["frailty_shape"]["value"]
    frailty = pd.Series(rng.gamma(k, 1 / k, len(pols)), index=pols)
    fr = pieces.policy_id.map(frailty).to_numpy()
    yrs = pieces.car_years.to_numpy()
    span_days = (pieces.stop - pieces.start).dt.days.to_numpy()

    rows, exp_rows = [], []
    for cov in covs:
        lam, mu, paid, pays = _expected(pieces, cov, rsk, truth.tables, truth.index, freq_names,
                                        truth.base_frequency[cov], truth.severity_mean[cov])
        cv = truth.severity_cv[cov]
        s = np.sqrt(np.log1p(cv ** 2))
        d, u = _limits(pieces, rsk, cov)
        n = rng.poisson(lam * yrs * fr)
        idx = np.repeat(np.arange(len(pieces)), n)
        offs = (rng.random(len(idx)) * span_days[idx]).astype(int)
        acc = pieces.start.to_numpy()[idx] + offs.astype("timedelta64[D]")
        # severity at the accident date, not the piece's midpoint
        base = pd.Timestamp(rsk["base_date"])
        mid = (pieces.start + (pieces.stop - pieces.start) / 2).to_numpy()[idx]
        shift = np.log(_at(truth.index, f"severity_{cov}", acc) / _at(truth.index, f"severity_{cov}", mid))
        x = np.exp(mu[idx] + shift + s * rng.standard_normal(len(idx)))
        loss = np.minimum(x, d[idx] + u[idx]) - d[idx]
        keep = loss > 0
        dcc = loss * rsk["dcc_ratio"]["values"][cov] * rng.gamma(4.0, 0.25, len(idx))
        rows.append(pd.DataFrame({
            "policy_id": pieces.policy_id.to_numpy()[idx][keep], "vehicle_id": pieces.vehicle_id.to_numpy()[idx][keep],
            "txn_id": pieces.txn_id.to_numpy()[idx][keep], "coverage": cov, "accident_date": acc[keep],
            "cat_event": "", "ground_up": np.round(x[keep], 2), "deductible": d[idx][keep],
            "limit": np.where(np.isinf(u[idx]), np.nan, u[idx])[keep],
            "ultimate_loss": np.round(loss[keep], 2), "ultimate_dcc": np.round(dcc[keep], 2)}))
        e = pd.DataFrame({"accident_year": pieces.accident_year, "car_years": yrs * pieces[f"has_{cov}"].astype(bool),
                          "earned_premium": pieces[f"annual_{cov}"].to_numpy(float) * yrs,
                          "onlevel_premium": onlevel[cov].to_numpy(float) * yrs,
                          "expected_claims": lam * yrs * pays, "expected_loss": lam * yrs * paid})
        e = e.groupby("accident_year").sum()
        e["expected_dcc"] = e.expected_loss * rsk["dcc_ratio"]["values"][cov]
        e["coverage"] = cov
        exp_rows.append(e.reset_index())

    claims = pd.concat(rows, ignore_index=True)
    expected = pd.concat(exp_rows, ignore_index=True)
    expected["expected_cat_loss"] = 0.0
    cat = _cat_claims(rng, rsk, pieces, expected)
    claims = pd.concat([claims, cat], ignore_index=True)
    claims["accident_date"] = pd.to_datetime(claims.accident_date).dt.date
    claims = claims.sort_values(["accident_date", "policy_id", "coverage"], kind="stable").reset_index(drop=True)
    claims.insert(0, "claim_id", [f"C{i + 1:08d}" for i in range(len(claims))])
    claims.insert(5, "accident_year", pd.to_datetime(claims.accident_date).dt.year)

    sim = claims.groupby(["accident_year", "coverage"]).agg(
        claims=("claim_id", "size"), loss=("ultimate_loss", "sum"), dcc=("ultimate_dcc", "sum"))
    expected = expected.merge(sim.reset_index(), on=["accident_year", "coverage"], how="left").fillna(
        {"claims": 0, "loss": 0.0, "dcc": 0.0})
    expected = expected.rename(columns={"claims": "simulated_claims", "loss": "simulated_loss",
                                        "dcc": "simulated_dcc"})
    cols = ["accident_year", "coverage", "car_years", "earned_premium", "onlevel_premium", "expected_claims",
            "expected_loss", "expected_dcc", "expected_cat_loss", "simulated_claims", "simulated_loss",
            "simulated_dcc"]
    expected = expected[cols].sort_values(["accident_year", "coverage"]).round(2).reset_index(drop=True)
    return Claims(claims=claims, expected=expected, truth=truth,
                  checks=checks(life, pieces, expected, truth, end))


def _cat_claims(rng, rsk: dict, pieces: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    out = []
    for ev in rsk["cat_events"]:
        day = pd.Timestamp(ev["date"])
        on = pieces[(pieces.start <= day) & (pieces.stop > day) & pieces.has_Comp.astype(bool)
                    & pieces.frequency_band.astype(str).isin(ev["frequency_band"])]
        mu, s = _lognormal(ev["severity"], ev["cv"])
        d = on.physical_damage_deductible.astype(float).to_numpy()
        paid, _ = _layer(d, np.full(len(d), np.inf), mu, s)
        mask = (expected.accident_year == day.year) & (expected.coverage == "Comp")
        expected.loc[mask, "expected_cat_loss"] += float(ev["hit_rate"] * paid.sum())
        hit = rng.random(len(on)) < ev["hit_rate"]
        x = np.exp(mu + s * rng.standard_normal(int(hit.sum())))
        loss = np.maximum(x - d[hit], 0)
        keep = loss > 0
        h = on[hit][keep]
        out.append(pd.DataFrame({
            "policy_id": h.policy_id.to_numpy(), "vehicle_id": h.vehicle_id.to_numpy(), "txn_id": h.txn_id.to_numpy(),
            "coverage": "Comp", "accident_date": day.to_datetime64(), "cat_event": ev["name"],
            "ground_up": np.round(x[keep], 2), "deductible": d[hit][keep], "limit": np.nan,
            "ultimate_loss": np.round(loss[keep], 2),
            "ultimate_dcc": np.round(loss[keep] * rsk["dcc_ratio"]["values"]["Comp"], 2)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------- checks

def checks(life: Lifecycle, pieces: pd.DataFrame, expected: pd.DataFrame, truth: TrueRisk, end: date) -> dict:
    from .lifecycle import summarise
    yr = summarise(life, "Y")
    yr = yr[pd.to_datetime(yr.period_start).dt.year <= end.year]
    exposure_gap = {}
    for cov in life.coverages:
        a = float(yr[f"earned_exposure_{cov}"].sum())
        b = float(expected.loc[expected.coverage == cov, "car_years"].sum())
        exposure_gap[cov] = round(b / a - 1, 5)
    e = expected.copy()
    e["noncat_simulated"] = e.simulated_loss  # cat losses are separated below
    iso = _iso()
    iso23 = iso[iso.quarter_ending.str.startswith("2023")]
    out = {"pieces": int(len(pieces)), "claims": int(expected.simulated_claims.sum()),
           "exposure_vs_step4_earned": exposure_gap, "by_coverage_latest_year": {}, "iso_2023_comparison": {}}
    for cov in life.coverages:
        c = e[e.coverage == cov].set_index("accident_year")
        last = c.loc[end.year]
        out["by_coverage_latest_year"][cov] = {
            "expected_loss_and_dcc_ratio_at_current_rates": round((last.expected_loss + last.expected_dcc)
                                                                  / last.onlevel_premium, 4),
            "expected_frequency_per_100": round(100 * last.expected_claims / last.car_years, 3),
            "expected_paid_severity": round(last.expected_loss / last.expected_claims, 0),
            "simulated_over_expected_loss": round((last.simulated_loss - last.expected_cat_loss)
                                                  / last.expected_loss, 4),
        }
        src = truth.settings["trend_source"][cov]
        if cov in truth.settings["paid_severity_2023q4"] or 2023 not in c.index:
            continue
        r = c.loc[2023]
        out["iso_2023_comparison"][cov] = {
            "book_frequency_per_100": round(100 * r.expected_claims / r.car_years, 3),
            "iso_frequency_per_100": round(float(iso23[f"{src}_frequency_per_100"].mean()), 3),
            "book_paid_severity": round(r.expected_loss / r.expected_claims, 0),
            "iso_paid_severity": round(float(iso23[f"{src}_severity"].mean()), 0),
        }
    tot = e.groupby("accident_year")[["onlevel_premium", "earned_premium", "expected_loss", "expected_dcc",
                                      "expected_cat_loss"]].sum()
    out["expected_loss_and_dcc_ratio_by_year_at_current_rates"] = {
        int(y): round((r.expected_loss + r.expected_dcc + r.expected_cat_loss) / r.onlevel_premium, 4)
        for y, r in tot.iterrows()}
    out["expected_loss_and_dcc_ratio_by_year_at_charged_rates"] = {
        int(y): round((r.expected_loss + r.expected_dcc + r.expected_cat_loss) / r.earned_premium, 4)
        for y, r in tot.iterrows()}
    out["schedule_p_liability"] = _schedule_p_check(e)
    return out


def _schedule_p_check(e: pd.DataFrame) -> dict:
    """Liability (BI, PD, MP, UM) loss and DCC ratio at charged rates against Schedule P peers of similar size."""
    bench = json.loads((DATA / "schedule_p_ppauto_benchmarks.json").read_text())["size_buckets"]
    liab = e[e.coverage.isin(["BI", "PD", "MP", "UM"])].groupby("accident_year")[
        ["earned_premium", "expected_loss", "expected_dcc"]].sum()
    size = float(liab.earned_premium.mean())
    bucket = "under $10M" if size < 10e6 else "$10M to $100M" if size < 100e6 else "over $100M"
    band = bench[bucket]["loss_ratio_at_120_months"]
    ratios = ((liab.expected_loss + liab.expected_dcc) / liab.earned_premium).round(4)
    return {"bucket": bucket, "p10": band["p10"], "p50": band["p50"], "p90": band["p90"],
            "by_year": {int(y): float(r) for y, r in ratios.items()},
            "years_inside_p10_p90": int(((ratios >= band["p10"]) & (ratios <= band["p90"])).sum())}


def generate(carrier: CarrierConfig, t: LineTemplate, book: Book | None = None,
             manuals: list[Manual] | None = None, life: Lifecycle | None = None) -> tuple[Lifecycle, Claims]:
    book = book if book is not None else draw_book(carrier, t)
    if manuals is None:
        manuals, _ = build_history(carrier, t, book)
    life = life if life is not None else simulate(carrier, t, book, manuals)
    return life, draw_claims(carrier, t, life, manuals)


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit("python -m ferguson_ratemaking.synth.risk <carrier.json or name> <output folder>")
    carrier, template = load_carrier(argv[1])
    _, cl = generate(carrier, template)
    cl.write(argv[2])
    print(json.dumps(cl.checks, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv)
