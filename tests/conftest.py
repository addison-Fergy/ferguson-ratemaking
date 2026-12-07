import math

from ferguson_ratemaking.rounding import round_half_up


def shown(actual: float, expected: float, decimals: int) -> bool:
    """True when `actual`, rounded half up the way the exhibit displays it, equals the printed value."""
    return math.isclose(round_half_up(actual, decimals), expected, abs_tol=10 ** -(decimals + 3))
