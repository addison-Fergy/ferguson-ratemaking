"""ISO Commercial Lines Manual experience rating example (Rule 6, CLM 11-18).

Printed in the Swiss Re CA commercial auto filing saved in the Ferguson Drive
folder (garage risk, State Group 1, expected loss ratio 0.650). Reproduces
Tables 6.B.2, 6.B.5 and 6.B.7 and the +7.2% debit with the engine's
commercial functions, rounding where the manual shows rounded values.
"""
from ferguson_ratemaking.commercial import experience_credit_debit, split_losses
from ferguson_ratemaking.rounding import round_half_up

ELR = 0.650
MANUAL_PREMIUM = 150_000
MSL = 177_000
CREDIBILITY, EER = 0.43, 0.993
DETREND = (0.925, 0.889, 0.855)   # latest, 2nd, 3rd year
LDF = (0.196, 0.079, 0.040)
# (basic limits indemnity, ALAE) per claim, by policy year
LOSSES = (
    [(1_000, 0), (2_200, 0), (10_000, 2_000)],
    [(7_000, 3_000), (100_000, 125_700), (7_000, 5_000)],
    [(16_500, 3_500), (5_500, 0), (10_500, 1_300), (20_800, 2_000)],
)


def test_iso_clm_rule_6_example():
    annual_loss_cost = ELR * MANUAL_PREMIUM
    assert annual_loss_cost == 97_500

    # Table 6.B.5: subject loss costs and the adjustment to ultimate.
    subject = [round_half_up(annual_loss_cost * d, 0) for d in DETREND]
    assert subject == [90_188, 86_678, 83_363]
    assert sum(subject) == 260_229
    adjustment = [round_half_up(s * EER * f, 0) for s, f in zip(subject, LDF)]
    assert adjustment == [17_553, 6_800, 3_311]
    assert sum(adjustment) == 27_664

    # Table 6.B.2: indemnity + ALAE per claim, limited by the MSL.
    by_year = [split_losses([i + a for i, a in year], MSL)[0] for year in LOSSES]
    assert by_year == [15_200, 199_000, 60_100]
    includable = sum(by_year)
    assert includable == 274_300
    assert split_losses([i + a for year in LOSSES for i, a in year], MSL)[1] == 48_700  # excess of MSL

    # Table 6.B.7 and Rule 6.B.8: AER and the experience modification.
    aer = round_half_up((includable + sum(adjustment)) / sum(subject), 3)
    assert includable + sum(adjustment) == 301_964
    assert aer == 1.160
    mod = experience_credit_debit(aer, EER, CREDIBILITY)
    assert round_half_up(mod, 3) == 0.072   # a 7.2% debit
