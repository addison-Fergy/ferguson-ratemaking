"""Cross-check limits, deductibles and credibility against the R package actuar.

Reference values in tests/data/actuar_reference.json come from actuar 3.3-4
(scripts/actuar_reference.R regenerates them): limited expected values of
fitted severity curves (levlnorm, levpareto, levweibull), the empirical
limited expected value (elev) on actuar's dental data, and Bühlmann-Straub
credibility (cm) on Hachemeister's (1975) state data.
"""
import json
import math
from pathlib import Path
from statistics import NormalDist

import pytest

from ferguson_ratemaking.credibility import buhlmann_credibility, buhlmann_straub, credibility_weighted
from ferguson_ratemaking.limits import (
    increased_limit_factor,
    las_from_distribution,
    ler_from_distribution,
    limited_average_severity,
    loss_elimination_ratio,
)

REF = json.loads((Path(__file__).parent / "data" / "actuar_reference.json").read_text())
N = NormalDist()
SURVIVAL = {
    "lognormal": lambda p: (lambda x: 1.0 if x <= 0 else 1 - N.cdf((math.log(x) - p["meanlog"]) / p["sdlog"])),
    "pareto": lambda p: (lambda x: (p["scale"] / (p["scale"] + x)) ** p["shape"]),
    "weibull": lambda p: (lambda x: math.exp(-((x / p["scale"]) ** p["shape"]))),
}


@pytest.mark.parametrize("dist", list(SURVIVAL))
def test_las_ilf_and_ler_match_actuar(dist):
    p = REF[dist]
    s = SURVIVAL[dist](p)
    las = [las_from_distribution(s, h, steps=200_000) for h in REF["limits"]]
    assert las == pytest.approx(p["lev"], rel=1e-6)
    ilf = [increased_limit_factor(x, las[0]) for x in las]
    assert ilf == pytest.approx([x / p["lev"][0] for x in p["lev"]], rel=1e-6)
    ler = [ler_from_distribution(s, d, p["mean"], steps=20_000) for d in REF["deductibles"]]
    assert ler == pytest.approx([x / p["mean"] for x in p["lev_ded"]], rel=1e-6)


def test_empirical_las_and_ler_match_actuar_elev():
    d = REF["dental"]
    buckets = [(1, x, x - 1e-9, x) for x in d["x"]]  # one bucket per claim
    assert [limited_average_severity(buckets, h) for h in d["limits"]] == pytest.approx(d["elev"], rel=1e-12)
    mean = sum(d["x"]) / len(d["x"])
    assert [loss_elimination_ratio(buckets, h) for h in d["limits"]] == pytest.approx(
        [e / mean for e in d["elev"]], rel=1e-12)


def test_buhlmann_straub_matches_actuar_cm():
    h = REF["hachemeister"]
    bs = buhlmann_straub(h["ratios"], h["weights"])
    assert bs.expected_process_variance == pytest.approx(h["epv"], rel=1e-12)
    assert bs.variance_of_hypothetical_means == pytest.approx(h["vhm"], rel=1e-12)
    assert list(bs.risk_means) == pytest.approx(h["state_means"], rel=1e-12)
    assert list(bs.credibility) == pytest.approx(h["credibility"], rel=1e-12)
    assert bs.collective == pytest.approx(h["collective"], rel=1e-12)
    assert list(bs.premiums) == pytest.approx(h["premiums"], rel=1e-12)
    # The engine's one-line Bühlmann Z and blend give the same answer from the estimates.
    for w, x, z, prem in zip(bs.risk_weights, bs.risk_means, h["credibility"], h["premiums"]):
        zz = buhlmann_credibility(w, bs.expected_process_variance, bs.variance_of_hypothetical_means)
        assert zz == pytest.approx(z, rel=1e-12)
        assert credibility_weighted(zz, x, bs.collective) == pytest.approx(prem, rel=1e-12)


def test_buhlmann_straub_no_between_variance_gives_zero_credibility():
    bs = buhlmann_straub([[1.0, 1.2, 0.8], [1.1, 0.9, 1.0]], [[10, 10, 10], [10, 10, 10]])
    assert bs.variance_of_hypothetical_means == 0 and bs.credibility == (0.0, 0.0)
    assert bs.premiums == pytest.approx((bs.collective, bs.collective))
