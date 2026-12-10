"""California Capital Insurance Group, CA Farmowners, SERFF CIGI-132522316.

Exhibit 14 (rate distribution) and Exhibit 20 (customer dislocation) as
printed in the filing PDF saved in the Ferguson Drive folder. The CA DOI
objected to both exhibits (objections 1 and 6 of the first round: totals not
tying, overall premium by territory different from the overall table). These
tests check that

* the engine's :func:`dislocation` reproduces the exhibit's counts, premiums and
  +5.0% overall change from a book with the same bands, and
* :mod:`exhibit_checks` finds the inconsistencies left in Exhibit 20 (stale
  average columns, the regulator's own kind of objection) and nothing else,
  and finds Exhibit 14 (as corrected after objection 6) ties.
"""
import pytest

from ferguson_ratemaking.capping import dislocation
from ferguson_ratemaking.exhibit_checks import DislocationRow, check_dislocation_rows, check_total

# low%, high%, policies, max $, avg $, current, proposed, avg current, avg proposed, shown %
EXHIBIT_20 = [
    (-25, -20, 1, -1779.94, -1779.94, 8393, 6613, 7371, 13815, -21),
    (-20, -15, 9, -432.20, -1169.70, 59775, 49248, 6642, 5472, -18),
    (-15, -10, 60, -174.85, -574.96, 287298, 253375, 4869, 4294, -12),
    (-10, -5, 222, -60.85, -329.75, 1021760, 948226, 4582, 4252, -7),
    (-5, 0, 542, -1.76, -108.77, 2512299, 2453999, 4687, 4578, -2),
    (0, 5, 462, 1270.99, 98.75, 2011615, 2057732, 4308, 4406, 2),
    (5, 10, 314, 1260.28, 253.27, 1072632, 1152160, 3416, 3669, 7),
    (10, 15, 269, 7157.75, 448.92, 969349, 1090107, 3604, 4052, 12),
    (15, 20, 213, 2183.41, 441.41, 544484, 638505, 2556, 2998, 17),
    (20, 25, 180, 3447.90, 474.23, 379521, 464883, 2108, 2583, 22),
    (25, 30, 122, 2158.31, 497.94, 224352, 285101, 1839, 2337, 27),
    (30, 35, 66, 3925.83, 687.33, 138503, 183867, 2099, 2786, 33),
    (35, 40, 38, 1546.75, 640.11, 65158, 89482, 1715, 2355, 37),
    (40, 45, 29, 1830.27, 690.84, 46990, 67024, 1620, 2311, 43),
    (45, 50, 20, 4094.47, 1006.05, 40314, 59429, 2122, 3128, 47),
    (50, 55, 26, 2777.51, 585.89, 30261, 46080, 1121, 1707, 52),
    (55, 60, 34, 880.72, 474.44, 28140, 44271, 828, 1302, 57),
    (60, 65, 15, 770.43, 461.18, 11112, 18030, 741, 1202, 62),
    (65, 70, 8, 2309.58, 967.59, 11506, 19247, 1438, 2406, 67),
    (70, 75, 1, 545.39, 545.39, 769, 1314, 769, 1314, 71),
    (75, 80, 1, 455.50, 455.50, 600, 1055, 600, 1055, 76),
    (85, 90, 11, 1208.02, 585.82, 7371, 13815, 670, 1256, 87),
    (110, 115, 1, 679.54, 679.54, 600, 1280, 600, 1280, 113),
    (145, 150, 1, 1655.72, 1655.72, 1136, 2792, 1136, 2792, 146),
]
TOTAL = DislocationRow(-1, 10, 2645, 9_473_938, 9_947_635, 3584, 3766, 178.72, 0.05)

# Exhibit 14, territory table: current, proposed
EXHIBIT_14_TERRITORY = [
    (5_534_411, 5_491_841), (958_743, 1_015_119), (169_381, 188_393), (104_705, 132_888),
    (54_850, 65_400), (86_334, 95_291), (892_614, 1_057_322), (32_086, 38_036),
    (161_321, 188_717), (206_824, 209_902), (265_225, 294_393), (1_505, 2_115),
    (187_777, 212_051), (22_034, 25_309), (193_597, 242_994), (392_993, 434_593),
    (135_629, 160_043), (1_384, 1_557), (44_450, 57_307), (28_074, 34_363),
]
EXHIBIT_14_OVERALL = (9_473_938, 9_947_635)


def rows():
    return [DislocationRow(lo / 100, hi / 100, n, cur, prop, ac, ap, avg, pct / 100)
            for lo, hi, n, _mx, avg, cur, prop, ac, ap, pct in EXHIBIT_20]


def test_engine_reproduces_exhibit_20_bands():
    # A book with each band's policies at that band's average premiums.
    current, proposed = [], []
    for _lo, _hi, n, _mx, _avg, cur, prop, *_ in EXHIBIT_20:
        current += [cur / n] * n
        proposed += [prop / n] * n
    breakpoints = [x / 100 for x in range(-30, 151, 5)]
    d = dislocation(current, proposed, breakpoints)
    assert d.policies == 2645
    assert round(d.overall_change, 4) == 0.0500
    assert d.minimum_change == pytest.approx(6613 / 8393 - 1)  # exhibit: -21.2%
    assert round(d.maximum_change, 3) == 1.458                 # exhibit: 145.7% (per-policy, unrounded)
    printed = {(lo / 100, hi / 100): (n, cur, prop) for lo, hi, n, _m, _a, cur, prop, *_ in EXHIBIT_20}
    for b in d.bands:
        n, cur, prop = printed.get((b.low, b.high), (0, 0, 0))
        assert b.policies == n
        assert b.current_premium == pytest.approx(cur)
        assert b.proposed_premium == pytest.approx(prop)


def test_exhibit_20_columns_tie_except_known_rows():
    findings = check_dislocation_rows(rows(), TOTAL)
    flagged = {(f.row, f.check) for f in findings}
    # Band premiums and counts sum to the total and give exactly +5.0%;
    # every band's change lies in its range and matches the % shown.
    assert not any(c in ("sum of parts", "change within band", "percent change") for _r, c in flagged)
    # Average columns that do not equal premium / count. -25% to -20% carries
    # the 85%-90% row's averages; the others look like counts from before the
    # company's double-counting fix (filing response 1, round 3).
    stale = {"-25% to -20%", "-15% to -10%", "-10% to -5%", "-5% to +0%", "+0% to +5%",
             "+45% to +50%", "+50% to +55%"}
    assert {r for r, _c in flagged if r != "Total"} == stale
    # The total row's averages: 3,584 / 3,766 / 178.72 vs 3,581.8 / 3,760.9 / 179.09.
    assert {c for r, c in flagged if r == "Total"} == {
        "average current premium", "average proposed premium"}
    total_dollar = [f for f in findings if f.row == "Total" and f.check == "average dollar change"]
    assert not total_dollar  # 178.72 vs 179.09 is inside the $1 tolerance
    assert check_dislocation_rows(rows(), TOTAL, dollar_tolerance=0.1)  # but not inside 10 cents


EXHIBIT_14_SHOWN_CHANGE = [-0.008, 0.059, 0.112, 0.269, 0.192, 0.104, 0.185, 0.185, 0.170, 0.015,
                           0.110, 0.405, 0.129, 0.149, 0.255, 0.106, 0.180, 0.125, 0.289, 0.224]


def test_exhibit_14_territory_table_ties_after_correction():
    # DOI objection 6 asked why the territory table's overall premium differed
    # from the first table; the company corrected the exhibit (response 6).
    # The version in this PDF ties to within $1 of rounding on 20 rows.
    cur = [c for c, _ in EXHIBIT_14_TERRITORY]
    prop = [p for _, p in EXHIBIT_14_TERRITORY]
    assert check_total("Territory current", cur, EXHIBIT_14_OVERALL[0], tolerance=10) == []
    assert check_total("Territory proposed", prop, EXHIBIT_14_OVERALL[1], tolerance=10) == []
    assert (sum(cur), sum(prop)) == (9_473_937, 9_947_634)
    assert check_total("Territory current", cur, EXHIBIT_14_OVERALL[0], tolerance=0.5)  # $1 short
    rows14 = [DislocationRow(-1, 10, 1, c, p, shown_change=x)
              for (c, p), x in zip(EXHIBIT_14_TERRITORY, EXHIBIT_14_SHOWN_CHANGE)]
    assert check_dislocation_rows(rows14, change_decimals=3) == []
    assert round(sum(prop) / sum(cur) - 1, 4) == 0.0500
    assert EXHIBIT_14_OVERALL == (TOTAL.current_premium, TOTAL.proposed_premium)  # Ex. 14 overall = Ex. 20 total
