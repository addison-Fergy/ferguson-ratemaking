"""AIG Property Casualty, Private Client Group personal auto class plan, California.
SERFF APCG-131307583 (CDI 18-150), filed 12/2017 with rate filing APCG-131307760
(CDI 18-148), revised through 3/2019; overall +6.9% on $45.6M in force.

Exhibit 4 is the sequential analysis: for every coverage (BI, PD, MP, UM,
Comp, Coll) and every rating factor, exposure, losses, expected pure premium,
current and proposed relativities by level, credibility, the off-balance
(exposure-weighted average relativity) and the §2632.8 factor weights.
Exhibit 7 is the CDI's Proxy Weighting form built from those weights.
Data: tests/data/ca_classplan_aig_2019.json, extracted by
scripts/extract_ca_classplan.py (106 sheets, about 2,800 levels).

What the filing's own numbers show:
* The engine reproduces every column of every sheet to 1e-5 or better, with
  the exceptions below, which are the filer's.
* Current weights on four sheets (some levels of MP years licensed and MP
  symbol, all of Comp and Coll vehicle height) use the *proposed* base rate
  instead of the current one; exact once that swap is made.
* MP severity band 4 shows a stale distribution (3.78% of exposure; its
  exposure is 3.96%), and the sheet's averages use the stale column.
* Three credibility-weighted cells (band 3, labelled "3 total", in Comp
  frequency, Comp severity and Coll severity) are overridden by hand.
* Exhibit 7 ordering (§2632.8(d)) holds on every coverage, by small margins
  for PD (25.90 > 25.48 > 25.46 > 25.35).

The rate filing's Exhibit 14 re-rated the in-force book instead of using
these exposure-weighted averages. For BI, mileage is +4.05% there and
+4.68% here, marital +5.14% vs +4.01%, the three multi-policy discounts
-10.7% vs -9.9%: the W&M Table 14.8 approximation error, on a real filing.
"""
import json
import math
from pathlib import Path

import pytest

from ferguson_ratemaking import california as ca
from ferguson_ratemaking.base_rate import average_factor_offbalance
from ferguson_ratemaking.classification import sequential_step

DATA = json.loads((Path(__file__).parents[1] / "data" / "ca_classplan_aig_2019.json").read_text())
COV = DATA["coverages"]
SHEETS = [(c, n) for c, v in COV.items() for n in v["sheets"]]
REL = 1e-5

# Filer's sheets where some levels' current weights use the proposed base rate.
CURRENT_WEIGHT_AT_PROPOSED_BASE = {("MP", "Years Licensed"), ("MP", "Symbol"), ("Comp", "Vehicle Height"),
                                   ("Coll", "Vehicle Height")}
STALE_DISTRIBUTION = {("MP", "Severity"): "4"}
CREDIBILITY_WEIGHT_OVERRIDES = {("Comp", "Frequency"): "3 total", ("Comp", "Severity"): "3 total",
                                ("Coll", "Severity"): "3 total"}


def close(a, b, rel=REL, abs_=1e-7):
    return a == pytest.approx(b, rel=rel, abs=abs_)


def step(s):
    return sequential_step(s["exposure"], s.get("total_loss") or [0.0] * len(s["exposure"]),
                           s["prior_pure_premium"], s["current"], s["proposed"], s["full_credibility"])


@pytest.mark.parametrize("cov, sheet", SHEETS)
def test_exhibit4_sequential_analysis(cov, sheet):
    s = COV[cov]["sheets"][sheet]
    if (cov, sheet) in STALE_DISTRIBUTION:
        pytest.skip("filer's stale distribution; see test_mp_severity_stale_distribution")
    r = step(s)
    assert close(sum(s["exposure"]), s["total"]["exposure"])
    assert close(r.average_current, s["total"]["current"])
    assert close(r.average_proposed, s["total"]["proposed"])
    override = CREDIBILITY_WEIGHT_OVERRIDES.get((cov, sheet))
    for i, level in enumerate(s["levels"]):
        assert close(r.distribution[i], s["distribution"][i]), level
        assert close(r.credibility[i], s["credibility"][i]), level
        assert close(r.balanced_current[i], s["balanced_current"][i]), level
        assert close(r.balanced_proposed[i], s["balanced_proposed"][i]), level
        if s.get("total_loss") and sheet != "GDD" and s["prior_pure_premium"][i]:
            assert close(r.average_loss[i], s["average_loss"][i]), level
            assert close(r.indicated[i], s["indicated"][i]), level
        if s.get("indicated") and s["indicated"][i] is not None and level != override:
            # Complement is the balanced current relativity, on the filed indication.
            z = r.credibility[i]
            assert close(z * s["indicated"][i] + (1 - z) * r.balanced_current[i], s["credibility_weighted"][i]), level


@pytest.mark.parametrize("cov, sheet", SHEETS)
def test_exhibit4_factor_weights(cov, sheet):
    s = COV[cov]["sheets"][sheet]
    if (cov, sheet) in STALE_DISTRIBUTION:
        pytest.skip("filer's stale distribution")
    bp, bc = s["base_rate_proposed"], s["base_rate_current"]
    prop = ca.factor_weight_by_level(s["proposed"], s["exposure"], bp)
    # Levels near the average have |Ri - 1| ~ 1e-5, where the filer's 1e-7 rounding of exposure totals
    # shows; a $2e-7 x base rate floor still checks every weight far past the 2 decimals Exhibit 7 prints.
    tol = 2e-7 * max(bp, bc)
    cur_at_current = ca.factor_weight_by_level(s["current"], s["exposure"], bc)
    cur_at_proposed = ca.factor_weight_by_level(s["current"], s["exposure"], bp)
    swapped = 0
    for i, level in enumerate(s["levels"]):
        assert close(prop[i], s["proposed_weight"][i], rel=1e-4, abs_=tol), level
        if not close(cur_at_current[i], s["current_weight"][i], rel=1e-4, abs_=tol):
            assert close(cur_at_proposed[i], s["current_weight"][i], rel=1e-4, abs_=tol), level
            swapped += 1
    assert (swapped > 0) == ((cov, sheet) in CURRENT_WEIGHT_AT_PROPOSED_BASE)
    assert close(sum(prop), s["total"]["proposed_weight"], rel=1e-4, abs_=tol)
    if s["factor"] in COV[cov]["index_weights"]:
        assert close(ca.factor_weight(s["proposed"], s["exposure"], bp), COV[cov]["index_weights"][s["factor"]],
                     rel=1e-4, abs_=tol)


def test_current_weights_swap_is_a_real_difference():
    """Comp vehicle height: every level's current weight uses $237 (proposed) instead of $270."""
    s = COV["Comp"]["sheets"]["Vehicle Height"]
    at_current = ca.factor_weight(s["current"], s["exposure"], s["base_rate_current"])
    assert at_current / s["total"]["current_weight"] == pytest.approx(270 / 237, rel=1e-5)


def test_mp_severity_stale_distribution():
    s = COV["MP"]["sheets"]["Severity"]
    i = s["levels"].index("4")
    share = s["exposure"][i] / sum(s["exposure"])
    assert share == pytest.approx(0.039622, abs=1e-6) and s["distribution"][i] == pytest.approx(0.037789, abs=1e-6)
    # The sheet's averages are weighted by the printed distribution, not by exposure.
    dist = s["distribution"]
    assert sum(c * d for c, d in zip(s["current"], dist)) == pytest.approx(s["total"]["current"], rel=1e-6)
    assert sum(p * d for p, d in zip(s["proposed"], dist)) == pytest.approx(s["total"]["proposed"], rel=1e-6)
    assert step(s).average_current / s["total"]["current"] - 1 == pytest.approx(0.00182, abs=1e-5)


def test_good_driver_discount_relativities():
    """CA Insurance Code §1861.025: the GDD sheet sets the indication from the 20% discount."""
    s = COV["BI"]["sheets"]["GDD"]
    share = s["exposure"][1] / sum(s["exposure"])
    no, yes = ca.good_driver_relativities(share)
    assert close(no, s["indicated"][0]) and close(yes, s["indicated"][1])
    assert close(yes / no, 0.8)


@pytest.mark.parametrize("cov", list(COV))
def test_exhibit7_proxy_weights_and_order(cov):
    ex7, idx = COV[cov]["exhibit7"], COV[cov]["index_weights"]
    dsr = idx["Good Driver Discount"] + idx["Driver Safety Record"]
    mandatory = [dsr, idx["Mileage"], idx["Years Licensed"]]
    assert [round(w, 2) for w in mandatory] == pytest.approx(
        [ex7["Driving Safety Record"], ex7["Miles Driven Per Year"], ex7["Years of Driving Experience"]], abs=0.006)
    optional = {k: v for k, v in ex7.items()
                if k not in ("Driving Safety Record", "Miles Driven Per Year", "Years of Driving Experience")}
    for name, w in optional.items():
        full = next(v for k, v in idx.items() if k.startswith(name))
        assert round(full, 2) == pytest.approx(w, abs=0.006), name
    assert ca.factor_order_violations(mandatory, optional) == []


def test_factor_order_flags_a_violation():
    assert ca.factor_order_violations([20.0, 23.0, 22.0], {"Frequency Band": 25.0}) == [
        "driving safety record (20.0) must outweigh miles driven (23.0)",
        "optional factor Frequency Band (25.0) must weigh less than years of driving experience (22.0)",
    ]


def test_offbalance_per_factor_and_combined():
    """Exposure-weighted off-balance per factor, combined with the engine's fallback."""
    sheets = COV["BI"]["sheets"]
    changes = {n: (s["current"], s["proposed"], s["exposure"]) for n, s in sheets.items()}
    per, off = average_factor_offbalance(changes)
    for n, s in sheets.items():
        assert per[n] == pytest.approx(s["total"]["proposed"] / s["total"]["current"], rel=1e-5)
    assert per["Mileage"] - 1 == pytest.approx(0.0468, abs=5e-5)  # rate Exhibit 14 (in-force re-rate): +4.05%
    assert per["Marital"] - 1 == pytest.approx(0.0401, abs=5e-5)  # Exhibit 14: +5.14%
    assert per["Has HomePCPE"] - 1 == pytest.approx(-0.0994, abs=5e-5)  # Exhibit 14: -10.7% (three discounts)
    assert 1 / off == pytest.approx(math.prod(per.values()))
    assert 1 / off - 1 == pytest.approx(0.1624, abs=5e-5)
