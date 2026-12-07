# Cross-check against public data. Not part of the test suite (needs the
# third-party `chainladder` package, which pulls in pandas/numpy):
#   python -m venv .venv-check && .venv-check/bin/pip install chainladder -e .
#   .venv-check/bin/python scripts/crosscheck_public_triangles.py
# Results on 2026-12-07 (chainladder 0.10.1): exact agreement (max relative
# difference 4e-16) on 6 classic triangles and on 758 CAS Schedule P triangles;
# the one-year backtest is summarized in the README.
"""Cross-check ferguson_ratemaking chain ladder against the chainladder package
on public triangles, and backtest one-year-ahead predictions on CAS Schedule P."""
import math, statistics, warnings
import numpy as np
import chainladder as cl
from ferguson_ratemaking.development import (Triangle, volume_weighted_average, simple_average,
    age_to_ultimate, chain_ladder_ultimates)
warnings.filterwarnings("ignore")

def to_ours(arr, origins, ages):
    rows = {}
    for i, o in enumerate(origins):
        vals = [float(v) for v in arr[i] if not math.isnan(v)]
        rows[o] = tuple(vals)
    return Triangle(tuple(ages), rows)

def ours_ultimates(tri, avg="volume"):
    fn = volume_weighted_average if avg == "volume" else simple_average
    sel = [fn(tri, j) for j in range(len(tri.ages) - 1)]
    cdfs = age_to_ultimate(sel)
    return [r.ultimate for r in chain_ladder_ultimates(tri, cdfs)], sel

# ---- 1. Classic published triangles --------------------------------------------
print("== Classic triangles: ours vs chainladder package ==")
for name in ["raa", "genins", "abc", "ukmotor", "mw2008", "quarterly"]:
    try:
        t = cl.load_sample(name)
    except Exception as e:
        print(name, "skip", e); continue
    if t.shape[1] > 1:
        t = t.iloc[:, 0]
    if name == "quarterly":
        t = t["paid"] if "paid" in t.columns else t
    arr = t.values[0, 0]
    origins = list(range(arr.shape[0])); ages = list(range(arr.shape[1]))
    ours, _ = ours_ultimates(to_ours(arr, origins, ages))
    for avg in ["volume", "simple"]:
        dev = cl.Development(average=avg).fit(t)
        theirs = cl.Chainladder().fit(dev.transform(t)).ultimate_.values[0, 0, :, -1]
        o, _ = ours_ultimates(to_ours(arr, origins, ages), avg)
        diff = max(abs(a / b - 1) for a, b in zip(o, theirs) if b)
        print(f"{name:10s} {avg:7s} origins={len(o):3d} total ours={sum(o):,.0f} theirs={np.nansum(theirs):,.0f} max rel diff={diff:.2e}")

# ---- 2. CAS Schedule P (clrd), every company x line ----------------------------
print("\n== CAS Schedule P (clrd): ours vs chainladder, every company/line ==")
clrd = cl.load_sample("clrd")
results = {"CumPaidLoss": [], "IncurLoss": []}
skipped = 0
for col in results:
    tri_all = clrd[col]
    dev = cl.Development(average="volume").fit(tri_all)
    ult_all = cl.Chainladder().fit(dev.transform(tri_all)).ultimate_.values[:, 0, :, -1]
    vals = tri_all.values[:, 0]
    for k in range(vals.shape[0]):
        arr = vals[k]
        # skip triangles with zeros/negatives in development (division undefined)
        if np.nanmin(arr) <= 0 if not np.all(np.isnan(arr)) else True:
            skipped += 1; continue
        if any(np.sum(~np.isnan(arr[i])) != 10 - i for i in range(10)):
            skipped += 1; continue
        try:
            o, _ = ours_ultimates(to_ours(arr, list(range(10)), list(range(12, 121, 12))))
        except ZeroDivisionError:
            skipped += 1; continue
        th = ult_all[k]
        results[col].append(max(abs(a / b - 1) for a, b in zip(o, th) if b))
for col, diffs in results.items():
    print(f"{col:12s} triangles={len(diffs)} worst rel diff={max(diffs):.2e} median={statistics.median(diffs):.2e}")
print("skipped (zero or negative cells):", skipped)

# ---- 3. Backtest: hide the 1997 diagonal, predict it from 1988-1996 -------------
print("\n== Backtest: predict the hidden latest year of development (Schedule P) ==")
lob_names = {}
for col in ["CumPaidLoss", "IncurLoss"]:
    tri_all = clrd[col]
    idx = tri_all.index
    vals = tri_all.values[:, 0]
    by_lob = {}
    for k in range(vals.shape[0]):
        arr = vals[k]
        if np.all(np.isnan(arr)) or np.nanmin(arr) <= 0:
            continue
        if any(np.sum(~np.isnan(arr[i])) != 10 - i for i in range(10)):
            continue
        # truncated triangle: drop latest diagonal (origin i has 10-i values; keep 9-i)
        rows = {}
        for i in range(10):
            v = [float(x) for x in arr[i] if not math.isnan(x)]
            if len(v) >= 2:
                rows[i] = tuple(v[:-1])
        tri = Triangle(tuple(range(12, 121, 12)), rows)
        try:
            sel = [volume_weighted_average(tri, j) for j in range(8)]
        except ZeroDivisionError:
            continue
        pred, act = 0.0, 0.0
        for i in range(1, 9):  # origins whose next age has a factor in the truncated triangle
            v = rows[i]; j = len(v) - 1
            pred += v[-1] * sel[j]
            act += float(arr[i][j + 1])
        lob = idx.iloc[k]["LOB"]
        by_lob.setdefault(lob, []).append(pred / act - 1)
    print(col)
    for lob, errs in sorted(by_lob.items()):
        a = [abs(e) for e in errs]
        print(f"  {lob:8s} n={len(errs):3d} median abs error={statistics.median(a):6.1%}  "
              f"mean signed={statistics.mean(errs):+6.1%}  within 5%={sum(x<=0.05 for x in a)/len(a):5.0%}")
