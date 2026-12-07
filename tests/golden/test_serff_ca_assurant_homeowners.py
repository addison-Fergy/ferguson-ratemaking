"""Golden tests on a real rate filing: American Security Insurance Company
(Assurant), Choice Homeowners, California. SERFF ASPX-132197145, CDI file
19-4599, filed 12/19/2019, approved 09/03/2020 at +6.9% (indicated +31.8%).

The filing uses California's Prior Approval Rate Template and Standard
Exhibits Template, so the tests rebuild the CDI's own pages from the inputs
printed in the filing: on-level factors (Exh 4), premium trend (Exh 5),
paid loss development (Exh 7), loss trend (Exh 8), non-modeled catastrophe
factor (Exh 9), credibility (Exh 10), and the rate calculation page (template
page 6), including the 10 CCR §2644 maximum/minimum permitted premium.

What does not tie exactly, and why, is noted on each test.
"""
import math

from conftest import shown, within_relative
from ferguson_ratemaking import california as ca
from ferguson_ratemaking.credibility import square_root_credibility
from ferguson_ratemaking.development import Triangle, age_to_ultimate, volume_weighted_average
from ferguson_ratemaking.onlevel import RateChange, parallelogram_onlevel_factor
from ferguson_ratemaking.rounding import round_half_up as r
from ferguson_ratemaking.trend import exponential_fit


# ---- Exhibit 4: quarterly on-level factors (parallelogram, annual policies) ---
EXH4 = {
    (2014, 1): 1.0450, (2014, 2): 1.0448, (2014, 3): 1.0371,
    (2014, 4): 1.0256, (2015, 1): 1.0143, (2015, 2): 1.0037, (2015, 3): 1.0000,
}


def test_onlevel_factors_match_with_template_effective_date():
    # Exhibit 2 (rate history) dates the +4.5% change 4/1/2014, but the factors
    # only reproduce with 6/15/2014, the "prior effective date" on template
    # page 1. With 4/1/2014 the 2014-2 factor would be 1.0392, not 1.0448.
    change = [RateChange(2014 + 165 / 365, 0.045)]
    for (y, q), printed in EXH4.items():
        start = y + (q - 1) / 4
        f = parallelogram_onlevel_factor(change, start, start + 0.25, term=1.0).factor
        # Within 0.0002: the filing likely uses actual written dates by day,
        # not the uniform-writing assumption of the parallelogram method.
        assert abs(f - printed) <= 0.0002, (y, q, f, printed)


# ---- Exhibit 5: premium trend --------------------------------------------------
ROLLING_EXPOSURES = [6434, 7205, 7619, 7749, 7819, 7822, 7771, 7701, 7617, 7528, 7416, 7271,
                     7107, 6938, 6764, 6591, 6433, 6271, 6122, 5979, 5823, 5688, 5570, 5472]
ROLLING_OLEP = [6760413, 7541198, 7944089, 8058549, 8144785, 8193318, 8196660, 8201843,
                8217010, 8220405, 8196421, 8128168, 8005711, 7868695, 7727567, 7584883,
                7478977, 7385000, 7292739, 7215653, 7099906, 7000973, 6923632, 6855344]
AVG_PREMIUM = [p / e for p, e in zip(ROLLING_OLEP, ROLLING_EXPOSURES)]


def test_premium_trend_fits():
    printed = {8: 0.044, 12: 0.042, 16: 0.040, 20: 0.041, 24: 0.036}
    for n, trend in printed.items():
        assert shown(exponential_fit(AVG_PREMIUM, last_n=n).annual_change, trend, 3)


def test_premium_trend_factors():
    t = exponential_fit(AVG_PREMIUM, last_n=16).annual_change  # selected 16-point
    factors = [r((1 + t) ** (2.5 + k), 3) for k in range(5, -1, -1)]
    assert factors == [1.345, 1.293, 1.243, 1.195, 1.148, 1.104]


# ---- Exhibit 8: loss trend ------------------------------------------------------
# rolling 4-quarter earned exposures, closed claims, reported claims, paid loss & DCCE
ROLL_CLOSED = [347, 394, 408, 447, 444, 492, 506, 480, 486, 454, 438, 432, 400, 387, 417, 422,
               400, 376, 306, 288, 311, 326, 354, 347]
ROLL_REPORTED = [360, 396, 426, 451, 456, 495, 501, 477, 470, 436, 429, 422, 402, 402, 428, 416,
                 406, 376, 310, 297, 300, 312, 342, 354]
ROLL_PAID = [3589108, 4523590, 4640420, 4585076, 5127044, 5546419, 5686540, 5669080, 4864111,
             4007196, 3849372, 4306430, 4550148, 4994504, 5718019, 6146556, 6635283, 6433659,
             5755574, 5002144, 4711207, 4815001, 4689278, 4538646]
CLOSED_FREQ = [c / e for c, e in zip(ROLL_CLOSED, ROLLING_EXPOSURES)]
REPORTED_FREQ = [c / e for c, e in zip(ROLL_REPORTED, ROLLING_EXPOSURES)]
PAID_SEV = [p / c for p, c in zip(ROLL_PAID, ROLL_CLOSED)]


def test_loss_trend_fits():
    printed = {  # closed frequency, reported frequency, paid severity
        8: (0.046, 0.027, -0.166), 12: (0.002, -0.013, 0.039), 16: (-0.014, -0.011, 0.154),
        20: (-0.017, -0.017, 0.105), 24: (0.001, -0.004, 0.084),
    }
    for n, row in printed.items():
        fits = [exponential_fit(s, last_n=n).annual_change for s in (CLOSED_FREQ, REPORTED_FREQ, PAID_SEV)]
        assert all(shown(f, p, 3) for f, p in zip(fits, row)), n


def loss_trend():
    freq = exponential_fit(CLOSED_FREQ, last_n=16).annual_change
    sev = exponential_fit(PAID_SEV, last_n=16).annual_change
    pure_premium = (1 + freq) * (1 + sev) - 1
    z = square_root_credibility(1430, 6000)  # Exh 10, 19 rolling quarters
    return pure_premium, z * pure_premium + (1 - z) * 0.056  # countrywide complement 5.6%


def test_credibility_weighted_loss_trend():
    pure_premium, weighted = loss_trend()
    assert shown(pure_premium, 0.138, 3)
    assert shown(weighted, 0.096, 3)
    factors = [r((1 + weighted) ** (2.5 + k), 3) for k in range(5, -1, -1)]
    assert factors == [1.988, 1.814, 1.655, 1.510, 1.378, 1.257]


# ---- Exhibit 7: paid loss & DCCE development (policy years ending Q2) --------
PAID = Triangle(tuple(range(12, 121, 12)), {
    2012: (65059, 157916, 161450, 161450, 161450, 161450, 161450, 161450),
    2013: (2636751, 3685290, 3910513, 3920625, 3941964, 3941964, 3941964),
    2014: (3533003, 5498438, 5761455, 5986044, 6412183, 6412183),
    2015: (3478421, 4314784, 4840688, 4873638, 4896084),
    2016: (3196939, 4229007, 4674260, 4988718),
    2017: (4342655, 6036984, 6440654),
    2018: (2403472, 3430452),
    2019: (2771092,),
})


def test_paid_development():
    selected = [volume_weighted_average(PAID, j, latest_n=3) if PAID.column(j) else 1.0 for j in range(9)]
    assert [r(f, 3) for f in selected[:4]] == [1.377, 1.094, 1.037, 1.032]
    cdfs = age_to_ultimate(selected)  # full precision, rounded only for display
    assert [r(c, 3) for c in cdfs[:4]] == [1.614, 1.171, 1.070, 1.032]
    ultimates = [round(PAID.latest(o)[1] * cdfs[len(PAID.rows[o]) - 1]) for o in PAID.origins]
    assert ultimates == [161450, 3941964, 6412183, 4896084, 5147329, 6894254, 4018289, 4471243]


# ---- Exhibits 9 and 10 ---------------------------------------------------------
def test_non_modeled_cat_factor():
    non_cat = [1543630, 5474138, 6189999, 3366266, 6927997, 4899966, 4061788]
    non_modeled = [0, 21305, 130867, 0, 81849, 850688, 189308]
    assert shown(1 + sum(non_modeled) / sum(non_cat), 1.039, 3)


def test_credibility():
    assert shown(square_root_credibility(1430, 6000), 0.488, 3)
    assert shown(square_root_credibility(818, 3000), 0.522, 3)


# ---- Template page 6: rate change calculation ----------------------------------
EP = [7584883, 7215653, 6855344]
PREM_TREND = [1.195, 1.148, 1.104]
FEES = [12398, 11089, 11743]
EXPOSURES = [6590, 5980, 5473]  # printed rounded; see note on per-exposure tests
LOSSES = [6425927, 3430452, 2771092]
DCCE = [14727, 0, 0]
LDF = [1.070, 1.171, 1.614]
LOSS_TREND = [1.510, 1.378, 1.257]
CAT = 1.039


def adjusted():
    prem = [e * t + f for e, t, f in zip(EP, PREM_TREND, FEES)]
    loss = [(l + d) * ldf * t * CAT for l, d, ldf, t in zip(LOSSES, DCCE, LDF, LOSS_TREND)]
    return prem, loss


def test_adjusted_premium_and_losses():
    prem, loss = adjusted()
    assert [round(p) for p in prem] == [9076333, 8294659, 7580043]
    # Printed: losses 10,787,282 + DCCE 24,723 for the first year, which the
    # template rounds separately; here they are combined. Off by $1 or $2.
    assert within_relative(loss, [10787282 + 24723, 5751393, 5841243], 1e-6)
    ratios = [l / p for l, p in zip(loss, prem)]
    assert [r(x, 3) for x in ratios] == [1.191, 0.693, 0.771]
    assert shown(sum(loss) / sum(prem), 0.898, 3)


# CDI parameters and insurer inputs from template pages 3.2, 4.1, 4.2, 6
NET_RETURN, RESERVES_AND_SURPLUS = 142_285_880, 4_554_812_658
INV_TAX = 27_360_957 / 142_285_880  # page 3.2 line (13), 19.2%
EXCLUDED = [7_535_524, 8_442_694, 7_074_749]
CW_EARNED = [5_241_579_516, 5_548_370_344, 6_726_481_832]
EFFICIENCY_WEIGHTED = 0.412  # page 4.2, 100% independent agency
PARAMS = dict(
    investment_tax_rate=INV_TAX, underwriting_tax_rate=0.21, loss_reserves_ratio=0.5359,
    uep_reserves_ratio=0.5144, surplus_ratio=0.97, leverage_factor=1.0290,
    max_rate_of_return=0.083, min_rate_of_return=-0.06,
)


def ca_inputs():
    y = ca.projected_yield(NET_RETURN, RESERVES_AND_SURPLUS)
    excluded = ca.excluded_expense_ratio(EXCLUDED, CW_EARNED)
    return y, excluded, EFFICIENCY_WEIGHTED - excluded


def test_cdi_parameters():
    y, excluded, eff = ca_inputs()
    assert shown(y, 0.031, 3) and shown(INV_TAX, 0.192, 3)
    assert shown(excluded, 0.001, 3) and shown(eff, 0.411, 3)
    fixed = ca.fixed_investment_income_factor(y, INV_TAX, 0.21, 0.5359)
    var = ca.variable_investment_income_factor(y, INV_TAX, 0.21, 0.5144, 0.97)
    assert shown(fixed, 0.017, 3) and shown(var, 0.047, 3)
    assert shown(ca.profit_factor(0.083, 1.0290, 0.21), 0.102, 3)
    assert shown(ca.profit_factor(-0.06, 1.0290, 0.21), -0.074, 3)
    # Page 5 carries the selected trends as entered (9.6%, 4.0%), so the
    # template's net trend uses those displayed values.
    net = ca.net_annual_trend(0.096, 0.040)
    assert shown(net, 0.054, 3)
    assert shown(ca.complement_trend(net, years=5.0), 0.233, 3)  # capped at 4 years


def test_credibility_weighted_losses_and_permitted_range():
    prem, loss = adjusted()
    y, _, eff = ca_inputs()
    rng0 = ca.permitted_range(1.0, 0.0, efficiency_standard=eff, yield_=y, **PARAMS)
    # Page 5 carries the selected trends as entered (9.6%, 4.0%), so the
    # template's net trend uses those displayed values.
    net = ca.net_annual_trend(0.096, 0.040)
    comp_trend = ca.complement_trend(net, years=4.0)
    z = square_root_credibility(818, 3000)

    tcrlp = sum(prem) / sum(EXPOSURES)
    actual = sum(loss) / sum(EXPOSURES)
    complement = ca.complement_loss_and_dcce(tcrlp, comp_trend, rng0.max_denom, 0.0, rng0.fixed_investment_income)
    credible = z * actual + (1 - z) * complement

    # Per-exposure values: within 0.03%. The template divides by unrounded
    # exposures (e.g. 5,472.6 for the latest year), the filing prints 5,473.
    assert within_relative([tcrlp, actual, complement, credible], [1382.91, 1241.78, 928.02, 1091.80], 3e-4)

    rng = ca.permitted_range(credible, 0.0, efficiency_standard=eff, yield_=y, **PARAMS)
    assert within_relative([rng.maximum, rng.minimum], [2006.72, 1510.15], 3e-4)
    assert shown(rng.max_denom, 0.53, 2) and shown(rng.min_denom, 0.71, 2)

    # Change at max/min against the latest year's adjusted premium per exposure
    # (printed 1,385.10). Per exposure this gives +9.0% / +44.9%. The template's
    # summary prints +9.2% / +45.1% because it multiplies the per-exposure
    # range by about 5,481 exposures but compares to the dollar premium for
    # 5,473: an internal inconsistency in the template, not in this engine.
    lo, hi = rng.change_at(1385.10)
    assert shown(lo, 0.090, 3) and shown(hi, 0.449, 3)
    assert shown(8_277_487 / 7_580_043 - 1, 0.092, 3) and shown(10_999_315 / 7_580_043 - 1, 0.451, 3)
    assert math.isclose(10_999_315 / 2006.72, 8_277_487 / 1510.15, rel_tol=1e-4)  # ~5,481 exposures
