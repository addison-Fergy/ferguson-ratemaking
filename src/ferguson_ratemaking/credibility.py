"""Credibility (W&M ch. 12)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence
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


@dataclass(frozen=True)
class BuhlmannStraub:
    expected_process_variance: float  # s^2, within-risk variance per unit weight
    variance_of_hypothetical_means: float  # a, between-risk variance (floored at 0)
    k: float  # EPV / VHM (inf when VHM is 0)
    risk_means: tuple[float, ...]
    risk_weights: tuple[float, ...]
    credibility: tuple[float, ...]
    collective: float  # credibility-weighted grand mean (the complement)
    premiums: tuple[float, ...]


def buhlmann_straub(ratios: Sequence[Sequence[float]], weights: Sequence[Sequence[float]]) -> BuhlmannStraub:
    """Empirical Bühlmann-Straub credibility from each risk's yearly ratios and weights.

    Nonparametric unbiased estimators (Bühlmann & Gisler 2005, ch. 4; the
    default of R's actuar::cm): s^2 = sum w_ij (x_ij - x_i)^2 / sum (n_i - 1);
    a = [sum w_i (x_i - x_w)^2 - (I - 1) s^2] / (w - sum w_i^2 / w).
    Z_i = w_i / (w_i + s^2 / a); the complement is sum Z_i x_i / sum Z_i.
    Use it for a class or territory with several years of experience, as a
    statistical alternative to a judgmental or square-root Z.
    """
    w_i = [sum(w) for w in weights]
    x_i = [sum(wj * xj for wj, xj in zip(w, x)) / wi for w, x, wi in zip(weights, ratios, w_i)]
    epv = sum(wj * (xj - xi) ** 2 for w, x, xi in zip(weights, ratios, x_i) for wj, xj in zip(w, x)) / sum(
        len(x) - 1 for x in ratios)
    w = sum(w_i)
    x_w = sum(wi * xi for wi, xi in zip(w_i, x_i)) / w
    vhm = (sum(wi * (xi - x_w) ** 2 for wi, xi in zip(w_i, x_i)) - (len(w_i) - 1) * epv) / (
        w - sum(wi * wi for wi in w_i) / w)
    vhm = max(vhm, 0.0)
    if vhm == 0.0:
        z = [0.0] * len(w_i)
        k = math.inf
        collective = x_w
    else:
        k = epv / vhm
        z = [wi / (wi + k) for wi in w_i]
        collective = sum(zi * xi for zi, xi in zip(z, x_i)) / sum(z)
    prem = [zi * xi + (1 - zi) * collective for zi, xi in zip(z, x_i)]
    return BuhlmannStraub(epv, vhm, k, tuple(x_i), tuple(w_i), tuple(z), collective, tuple(prem))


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
