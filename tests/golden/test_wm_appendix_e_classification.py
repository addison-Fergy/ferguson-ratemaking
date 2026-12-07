"""Golden tests: W&M Basic Ratemaking 5th ed., Appendix E (univariate classification)."""
from ferguson_ratemaking.classification import (
    loss_ratio_relativities,
    pure_premium_relativities,
    relativity_change_with_offbalance,
)
from ferguson_ratemaking.implementation import weighted_average
from ferguson_ratemaking.rounding import round_half_up as r

from conftest import within_relative

LEVELS = ["J", "K", "L", "M", "N", "P"]
EXPOSURES = [16_520, 11_328, 1_266, 12_836, 4_200, 11_538]
LOSSES = [878_200, 740_940, 136_830, 888_582, 753_156, 518_146]
CURRENT = [1.00, 1.15, 1.95, 1.35, 3.50, 0.85]


def test_pure_premium_approach():
    # The exhibit divides pure premiums rounded to cents (69.23 / 67.88 = 1.0199; full precision 1.0198).
    full = pure_premium_relativities(LEVELS, EXPOSURES, LOSSES, CURRENT, 11_050, "J")
    assert r(full.rows[3].indicated, 4) == 1.0198
    res = pure_premium_relativities(LEVELS, EXPOSURES, LOSSES, CURRENT, 11_050, "J", decimals=2)
    assert r(res.current_average, 4) == 1.2802
    assert [r(x.indicated, 4) for x in res.rows] == [0.7831, 0.9636, 1.5922, 1.0199, 2.6417, 0.6616]
    assert [r(x.credibility, 2) for x in res.rows] == [1.00, 1.00, 0.34, 1.00, 0.62, 1.00]
    # The exhibit also rounds credibility (0.34) and the normalized current relativity
    # before weighting; the engine doesn't, so these match within 0.1%
    # (largest gap: class N, 2.6771 vs 2.6767).
    assert within_relative([x.credibility_weighted for x in res.rows], [0.7831, 0.9636, 1.5467, 1.0199, 2.6767, 0.6616], 0.001)
    assert within_relative([x.at_base for x in res.rows], [1.0000, 1.2305, 1.9751, 1.3024, 3.4181, 0.8448], 0.001)
    selected = [1.00, 1.23, 1.98, 1.30, 3.42, 0.84]
    assert r(weighted_average(selected, EXPOSURES), 4) == 1.2776
    # Weight by premium; the exhibit's proxy is exposures x current relativity
    # (Tot10 / Tot5 - 1 = 1.2776 / 1.2802 - 1). Plain exposure weights give +0.2%, the wrong sign.
    premium_proxy = [x * c for x, c in zip(EXPOSURES, CURRENT)]
    assert r(relativity_change_with_offbalance(CURRENT, selected, EXPOSURES)[1], 3) == 0.002
    changes, overall, after = relativity_change_with_offbalance(CURRENT, selected, premium_proxy)
    assert [r(c, 3) for c in changes] == [0.0, 0.070, 0.015, -0.037, -0.023, -0.012]
    assert r(overall, 3) == -0.002
    assert [r(a, 3) for a in after] == [0.002, 0.072, 0.017, -0.035, -0.021, -0.010]


PREMIUM_CRL = [1_114_932, 917_284, 166_314, 1_162_236, 1_056_318, 666_978]
CLAIMS = [826, 652, 124, 866, 736, 490]


def test_loss_ratio_approach():
    # The exhibit divides loss ratios rounded to 0.1% (82.3% / 77.0%; full precision gives 6.8% for L).
    full = loss_ratio_relativities(LEVELS, PREMIUM_CRL, LOSSES, CLAIMS, CURRENT, 663, "J")
    assert r(full.rows[2].indicated, 3) == 0.068
    res = loss_ratio_relativities(LEVELS, PREMIUM_CRL, LOSSES, CLAIMS, CURRENT, 663, "J", decimals=3)
    assert [r(x.indicated, 3) for x in res.rows] == [0.023, 0.049, 0.069, -0.006, -0.074, 0.009]
    assert [r(x.credibility, 2) for x in res.rows] == [1.00, 0.99, 0.43, 1.00, 1.00, 0.86]
    # The exhibit rounds the credibility-weighted change to 0.1% before applying it
    # (J: 1.023 x 1.00); the engine applies 2.34%, so relativities match within 0.1%
    # (largest gap: class L at base, 1.9622 vs 1.9633).
    assert within_relative([x.credibility_weighted for x in res.rows], [1.0230, 1.2064, 2.0085, 1.3419, 3.2410, 0.8568], 0.001)
    assert within_relative([x.at_base for x in res.rows], [1.0000, 1.1793, 1.9633, 1.3117, 3.1681, 0.8375], 0.001)
    selected = [1.00, 1.18, 1.96, 1.31, 3.17, 0.84]
    changes, overall, after = relativity_change_with_offbalance(CURRENT, selected, PREMIUM_CRL)
    assert [r(c, 3) for c in changes] == [0.0, 0.026, 0.005, -0.030, -0.094, -0.012]
    assert r(overall, 3) == -0.023
    # Class P: the exhibit divides the displayed -1.2% and -2.3% (0.988 / 0.977 = +1.1%);
    # at full precision it is +1.15%, which rounds to +1.2%. One-tenth-of-a-point gap.
    assert [r(a, 3) for a in after] == [0.024, 0.050, 0.029, -0.007, -0.073, 0.012]
