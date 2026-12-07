"""Credibility (W&M ch. 12)."""
from __future__ import annotations

import math
from statistics import NormalDist

from .audit import Selection, value_of


def classical_full_credibility_claims(probability: float = 0.90, tolerance: float = 0.05) -> float:
    """Expected claims for full credibility, limited fluctuation: (z_{(1+p)/2} / k)^2.

    p = 90%, k = 5% gives 1,082.2, the standard most filings round to 1,082.
    """
    z = NormalDist().inv_cdf((1.0 + probability) / 2.0)
    return (z / tolerance) ** 2


def square_root_credibility(claims: float, full_standard: float | Selection) -> float:
    """Z = min(1, sqrt(n / n_full))."""
    return min(1.0, math.sqrt(claims / value_of(full_standard)))


def buhlmann_credibility(n: float, expected_process_variance: float, variance_of_hypothetical_means: float) -> float:
    """Z = N / (N + K), K = EPV / VHM."""
    k = expected_process_variance / variance_of_hypothetical_means
    return n / (n + k)


def credibility_weighted(z: float, observed: float, complement: float) -> float:
    return z * observed + (1.0 - z) * complement


def trended_present_rates_complement(
    last_indicated_change: float,
    last_change_taken: float,
    loss_trend: float | Selection,
    premium_trend: float | Selection,
    trend_period_years: float,
) -> float:
    """Complement from the prior review (W&M ch. 12; Appendix A, Credibility exhibit).

    Residual indication = (1 + last indicated) / (1 + last taken) - 1, then
    trended by net trend = (1 + loss trend) / (1 + premium trend) - 1.
    """
    residual = (1.0 + last_indicated_change) / (1.0 + last_change_taken)
    net = (1.0 + value_of(loss_trend)) / (1.0 + value_of(premium_trend))
    return residual * net ** trend_period_years - 1.0
