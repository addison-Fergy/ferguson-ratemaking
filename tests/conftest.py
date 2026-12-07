import math

from ferguson_ratemaking.rounding import round_half_up


def shown(actual: float, expected: float, decimals: int) -> bool:
    """True when `actual`, rounded half up the way the exhibit displays it, equals the printed value."""
    return math.isclose(round_half_up(actual, decimals), expected, abs_tol=10 ** -(decimals + 3))


def within_display_unit(actual: list[float], expected: list[float], decimals: int) -> bool:
    """True when each value is within one unit of the last printed digit.

    Used where an exhibit rounds several intermediate columns (each at its own
    precision) and multiplies the rounded values; the engine computes at full
    precision, so it can differ by one unit in the last digit.
    """
    unit = 10 ** -decimals
    return all(abs(a - e) <= unit + 1e-12 for a, e in zip(actual, expected))


def within_relative(actual: list[float], expected: list[float], rel: float) -> bool:
    """True when every value is within `rel` (e.g. 0.001 = 0.1%) of the printed value."""
    return all(abs(a / e - 1) <= rel for a, e in zip(actual, expected))
