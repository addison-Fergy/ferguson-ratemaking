"""Rebuild W&M Basic Ratemaking Appendix A (auto PD liability) and print the exhibit.

Run from the repo root:  python examples/appendix_a_auto.py

Every number below is either a data input printed in Appendix A or a
selection the textbook's actuary made (marked SELECTION). Change a
selection and rerun to see how the indication moves.
"""
from ferguson_ratemaking.audit import Selection
from ferguson_ratemaking.credibility import square_root_credibility, trended_present_rates_complement
from ferguson_ratemaking.development import age_to_ultimate
from ferguson_ratemaking.expenses import ExpenseCategory, premium_based_projection
from ferguson_ratemaking.indication import ExperienceYear, loss_ratio_indication
from ferguson_ratemaking.onlevel import RateChange, parallelogram_onlevel_factor
from ferguson_ratemaking.rounding import round_half_up as r
from ferguson_ratemaking.trend import (
    average_accident_date_accident_year,
    average_accident_date_future,
    average_written_date_future,
    two_step_loss_trend,
    two_step_premium_trend,
)

# ---- Inputs: policy terms and dates --------------------------------------
TERM = 0.5            # six-month policies
EFFECTIVE = 2017.0    # proposed effective date 1/1/2017, rates in effect one year
YEARS = [2011, 2012, 2013, 2014, 2015]

# ---- Data -----------------------------------------------------------------
RATE_CHANGES = [RateChange(2011.25, -0.05), RateChange(2012.5, 0.10), RateChange(2013.75, 0.05),
                RateChange(2014.5, -0.02), RateChange(2015.75, 0.05), RateChange(2016.0, 0.05)]
EARNED_PREMIUM = {2011: 1_122_372, 2012: 1_154_508, 2013: 1_280_545, 2014: 1_369_976, 2015: 1_397_750}
EARNED_EXPOSURE = {2011: 12_900, 2012: 13_020, 2013: 13_130, 2014: 13_258, 2015: 13_380}
LATEST_AVG_WRITTEN_PREMIUM = 115.35   # year ending 4Q2015, at current rate level
REPORTED_LOSS_ALAE = {2011: 856_495, 2012: 867_184, 2013: 835_120, 2014: 821_509, 2015: 797_866}
AGE_INDEX = {2011: 4, 2012: 3, 2013: 2, 2014: 1, 2015: 0}  # 63, 51, 39, 27, 15 months
STATE_WP = [1_289_484, 1_380_129, 1_407_811]
EXPENSES = [
    ExpenseCategory("General", [29_143_368, 29_940_978, 30_763_160], [466_001_205, 478_971_842, 491_904_082], 0.75),
    ExpenseCategory("Other Acquisition", [40_158_296, 40_912_479, 41_652_543], [468_850_020, 482_345_783, 495_356_701], 0.75),
    ExpenseCategory("Licenses and Fees", [3_124, 3_190, 3_229], STATE_WP, 1.0),
    ExpenseCategory("Commission and Brokerage", [145_073, 154_235, 158_712], STATE_WP, 0.0),
    ExpenseCategory("Taxes", [27_338, 27_549, 29_853], STATE_WP, 0.0),
]

# ---- Selections (actuarial judgment) ---------------------------------------
LDFS = [1.0665, 1.0279, 1.0208, 0.9799]           # SELECTION, from the Loss Development exhibit
TAIL = 1.0                                          # SELECTION
PREMIUM_TREND = Selection("projected premium trend", 0.02, "W&M App. A", "fits of 1.9% to 2.1%")
LOSS_TREND_CURRENT = Selection("current pure premium trend", -0.005, "W&M App. A", "freq -1.0%, sev +0.5%")
LOSS_TREND_PROJECTED = Selection("projected pure premium trend", 0.005, "W&M App. A", "freq -1.0%, sev +1.5%")
ULAE_FACTOR = 1.143                                 # SELECTION: 1 + selected ULAE ratio 14.3%
PROFIT = Selection("UW profit provision", 0.05, "W&M App. A", "company target")
FULL_CREDIBILITY_CLAIMS = 1_082                     # SELECTION: classical, p=90%, k=5%


def main() -> None:
    cdfs = [r(c, 4) for c in age_to_ultimate(LDFS, TAIL)]
    prem_period = average_written_date_future(EFFECTIVE, 1.0) - 2015.5
    loss_proj_period = average_accident_date_future(EFFECTIVE, TERM, 1.0) - 2015.5

    rows = []
    for y in YEARS:
        crl = r(parallelogram_onlevel_factor(RATE_CHANGES, y, y + 1, term=TERM, decimals=4).factor, 4)
        pt = two_step_premium_trend(EARNED_PREMIUM[y] * crl / EARNED_EXPOSURE[y],
                                    LATEST_AVG_WRITTEN_PREMIUM, PREMIUM_TREND, prem_period)
        lt = two_step_loss_trend(LOSS_TREND_CURRENT, 2015.5 - average_accident_date_accident_year(y),
                                 LOSS_TREND_PROJECTED, loss_proj_period)
        rows.append(ExperienceYear(
            year=y, earned_premium=EARNED_PREMIUM[y], current_rate_level_factor=crl,
            premium_trend_factor=r(r(pt.current_factor, 4) * r(pt.projected_factor, 4), 4),
            reported_loss_and_alae=REPORTED_LOSS_ALAE[y], loss_development_factor=cdfs[AGE_INDEX[y]],
            loss_trend_factor=r(lt.total_factor, 4), ulae_factor=ULAE_FACTOR))

    exp = premium_based_projection(EXPENSES, decimals=3)
    ind = loss_ratio_indication(rows, r(exp.fixed_ratio, 3), r(exp.variable_ratio, 3), PROFIT)

    print(f"{'AY':>4} {'EP':>11} {'CRL':>7} {'PremTr':>7} {'Proj EP':>11} {'Rep L+ALAE':>11} "
          f"{'LDF':>7} {'LossTr':>7} {'ULAE':>6} {'Proj L+LAE':>11} {'LR':>6}")
    for y in ind.years:
        print(f"{y.year:>4} {y.earned_premium:>11,.0f} {y.current_rate_level_factor:>7.4f} "
              f"{y.premium_trend_factor:>7.4f} {y.projected_premium:>11,.0f} {y.reported_loss_and_alae:>11,.0f} "
              f"{y.loss_development_factor:>7.4f} {y.loss_trend_factor:>7.4f} {y.ulae_factor:>6.3f} "
              f"{y.projected_loss_and_lae:>11,.0f} {y.projected_loss_ratio:>6.1%}")
    print(f"\nProjected loss & LAE ratio      {ind.weighted_loss_ratio:7.1%}")
    print(f"Fixed expense provision         {ind.fixed_expense_ratio:7.1%}")
    print(f"Variable expense provision      {ind.variable_expense_ratio:7.1%}")
    print(f"UW profit provision             {ind.profit_provision:7.1%}")
    print(f"Variable permissible loss ratio {ind.variable_permissible_loss_ratio:7.1%}")
    print(f"Indicated rate change           {ind.indicated_change:7.1%}")
    z = square_root_credibility(3_612, FULL_CREDIBILITY_CLAIMS)
    comp = trended_present_rates_complement(0.132, 0.05, LOSS_TREND_PROJECTED, PREMIUM_TREND, 1.0)
    print(f"Credibility                     {z:7.1%}")
    print(f"Complement (trended present)    {comp:7.1%}")
    print(f"Credibility-weighted change     {z * ind.indicated_change + (1 - z) * comp:7.1%}")
    print("\nAudit trail:")
    for s in ind.steps:
        print(f"  {s.name}: {s.value:.4f} = {s.formula}  ({s.reference})")


if __name__ == "__main__":
    main()
