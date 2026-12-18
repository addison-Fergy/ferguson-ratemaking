"""Pull the California ISO Fast Track series out of a public CSAA rate filing.

CSAA General's 2024 California private passenger auto filing (SERFF
WSUN-134134042, public on SERFF Filing Access) shows, in the CDI standard
exhibit template (StdExhTl, sheet "4.Exhibit 8"), ISO Fast Track statewide
industry data for California: earned car-years, paid claim counts and paid
losses for each calendar quarter, 2017 Q2 to 2023 Q4, for bodily
injury, property damage, comprehensive and collision. CSAA also shows its own
medical payments and uninsured motorist severities, which the generator uses
for those two coverages (Fast Track has no separate series for them).

The generator's true trend (step 5) follows this series, so the synthetic
carrier's frequency and severity move the way California's did (the 2020-21
drop in claim frequency, the 2021-23 jump in repair and injury costs).

Wawanesa General's 2025 California filing (SERFF WAWA-134754803, newer CDI
template, sheet "7.Exhibit 8") shows the same Fast Track BI and PD series
(beside its UM coverages) through 2025 Q1; passing it as a second file
appends the quarters after CSAA's last, for BI and PD only.

Usage: python scripts/extract_iso_fast_track.py "<CSAA StdExhTl (No Variance).xlsm>" ["<Wawanesa StdExhTl.xlsm>"]
Writes src/ferguson_ratemaking/synth/data/iso_fast_track_ca.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import openpyxl

OUT = Path(__file__).resolve().parents[1] / "src/ferguson_ratemaking/synth/data/iso_fast_track_ca.csv"
# first column of each coverage block in the Fast Track section of "4.Exhibit 8"
BLOCKS = {"BI": 1, "PD": 19, "Comp": 91, "Coll": 109}


# Wawanesa: Fast Track BI beside UM BI (column 55), Fast Track PD beside UM PD (column 73)
WAWA_BLOCKS = {"BI": 55, "PD": 73}


def wawanesa(path: str, after: str) -> list[dict]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(wb["7.Exhibit 8"].iter_rows(values_only=True))
    head = next(i for i, r in enumerate(rows) if any(isinstance(x, str) and "FastTrack" in x for x in r))
    out = []
    for r in rows[head + 1:]:
        if not isinstance(r[1], (int, float)) or r[1] < 20000:
            if out:
                break
            continue
        q = int(r[1])
        label = f"{q // 10}Q{q % 10}"
        if label <= after:
            continue
        rec = {"quarter_ending": label}
        for cov, c in WAWA_BLOCKS.items():
            exposure, claims, paid = float(r[c + 2]), float(r[c + 3]), float(r[c + 5])
            rec[f"{cov}_frequency_per_100"] = round(100 * claims / exposure, 4)
            rec[f"{cov}_severity"] = round(paid / claims, 2)
        out.append(rec)
    return out


def main(path: str, wawa: str | None = None) -> None:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(wb["4.Exhibit 8"].iter_rows(values_only=True))
    head = next(i for i, r in enumerate(rows) if any(isinstance(x, str) and "Fast Track" in x for x in r))
    out = []
    for r in rows[head + 1:]:
        if not isinstance(r[1], (int, float)) or r[1] < 20000:
            if out:
                break
            continue
        q = int(r[1])
        rec = {"quarter_ending": f"{q // 10}Q{q % 10}"}
        for cov, c in BLOCKS.items():
            assert int(r[c]) == q
            exposure, claims, paid = float(r[c + 2]), float(r[c + 3]), float(r[c + 5])
            rec[f"{cov}_frequency_per_100"] = round(100 * claims / exposure, 4)
            rec[f"{cov}_severity"] = round(paid / claims, 2)
        out.append(rec)
    if wawa:
        out += wawanesa(wawa, out[-1]["quarter_ending"])
    with OUT.open("w", newline="") as f:
        f.write("# ISO Fast Track, California private passenger auto, single calendar quarters: paid claims per 100 earned car-years and paid loss per paid claim.\n"
                "# Source: CSAA General Insurance Co. rate filing SERFF WSUN-134134042, CDI standard exhibit 8.\n"
                "# CSAA's own rolling four quarters to 2023Q4: medical payments paid severity 3059.12, "
                "uninsured motorist BI 21674.53.\n"
                + ("# BI and PD after 2023Q4: Wawanesa General Insurance Co. rate filing SERFF WAWA-134754803, CDI "
                   "standard exhibit 8 (Comp and Coll not shown there).\n" if wawa else ""))
        w = csv.DictWriter(f, fieldnames=list(out[0]), restval="")
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} quarters -> {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
