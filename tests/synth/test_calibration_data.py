"""Public calibration data saved by scripts/fetch_calibration_data.py."""
import json
from importlib import resources

import pandas as pd

DATA = resources.files("ferguson_ratemaking.synth") / "data"


def test_cpi_series_present_and_monthly():
    cpi = pd.read_csv(DATA / "cpi_monthly.csv", comment="#", index_col="month", parse_dates=True)
    assert list(cpi.columns) == ["CPIMEDSL", "CUSR0000SETD", "CUSR0000SETA02", "CPIAUCSL"]
    assert cpi.index[0] == pd.Timestamp("1985-01-01") and cpi.index[-1] >= pd.Timestamp("2026-01-01")
    assert cpi.index.to_series().diff().dt.days.dropna().between(28, 31).all()
    # medical care has outrun general inflation since 1985
    growth = cpi.iloc[-1] / cpi.iloc[0]
    assert growth.CPIMEDSL > growth.CPIAUCSL > 1


def test_schedule_p_benchmarks_are_ordered():
    b = json.loads((DATA / "schedule_p_ppauto_benchmarks.json").read_text())
    assert b["companies"] > 100
    for bucket in b["size_buckets"].values():
        lr = bucket["loss_ratio_at_120_months"]
        assert 0.3 < lr["p10"] <= lr["p50"] <= lr["p90"] < 1.2
        for measure in ("paid", "case_incurred"):
            ages = bucket["link_ratios"][measure]
            assert len(ages) == 9
            for q in ages.values():
                assert q["p10"] <= q["p50"] <= q["p90"]
            # paid develops more than case incurred at 12-24 months
        assert bucket["link_ratios"]["paid"]["12-24"]["p50"] > bucket["link_ratios"]["case_incurred"]["12-24"]["p50"]
