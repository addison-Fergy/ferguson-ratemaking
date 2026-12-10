"""Increased limits, deductibles, excess layers and insurance to value (W&M ch. 11, 12).

Assumptions as in W&M: all expenses variable and uniform by limit or
deductible, so a relativity is a ratio of expected losses (and LAE).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .rounding import maybe_round

# A size-of-loss bucket: (claims, total ground-up losses, lower bound, upper bound).
# Every loss in the bucket is > lower and <= upper (upper None = unbounded).
Bucket = tuple[float, float, float, float | None]


def limited_losses(buckets: Sequence[Bucket], limit: float) -> float:
    """Sum of min(X, limit) over all claims, from bucketed ground-up data.

    Exact when no bucket straddles the limit (W&M's tables put limits on bucket edges).
    """
    total = 0.0
    for n, losses, lo, hi in buckets:
        if hi is not None and hi <= limit:
            total += losses
        elif lo >= limit:
            total += n * limit
        else:
            raise ValueError(f"bucket ({lo}, {hi}] straddles the limit {limit}")
    return total


def limited_average_severity(buckets: Sequence[Bucket], limit: float) -> float:
    """LAS(H) = sum min(X, H) / claims (W&M ch. 11, uncensored data)."""
    return limited_losses(buckets, limit) / sum(b[0] for b in buckets)


def increased_limit_factor(las_limit: float, las_basic: float) -> float:
    """ILF(H) = LAS(H) / LAS(B), assuming frequency does not vary by limit."""
    return las_limit / las_basic


@dataclass(frozen=True)
class CensoredLayer:
    lower: float
    upper: float
    losses_in_layer: float
    claims_in_layer: float  # claims reaching the layer
    claims_eligible: float  # all claims on policies with limit >= upper
    layer_severity: float  # losses / claims reaching the layer
    probability_reaching: float
    contribution: float  # = losses / eligible claims, added to LAS


def las_from_censored(
    by_policy_limit: Mapping[float, Sequence[tuple[float, float, float, float | None]]],
    limits: Sequence[float],
    decimals: int | None = None,
) -> tuple[list[float], list[CensoredLayer]]:
    """Layer-by-layer LAS from losses censored at the policy limit (W&M Table 11.6).

    ``by_policy_limit[L]``: buckets (claims, censored losses, lower, upper) for
    policies with limit L. ``limits``: the ascending limits to price; the first
    is the basic limit. ``decimals`` rounds each layer's contribution before
    adding, as W&M does (dollars: 0). Each layer (prev, next] uses only policies whose limit
    is >= the top of the layer. Returns (LAS at each limit, layer detail).
    """
    limits = sorted(limits)
    layers: list[CensoredLayer] = []
    las = []
    prev = 0.0
    acc = 0.0
    for top in limits:
        eligible = {L: b for L, b in by_policy_limit.items() if L >= top}
        n_elig = sum(n for b in eligible.values() for n, *_ in b)
        in_layer = 0.0
        n_reach = 0.0
        for buckets in eligible.values():
            for n, losses, lo, hi in buckets:
                if hi is not None and hi <= prev:
                    continue  # entirely below the layer
                n_reach += n
                if lo >= top:
                    in_layer += n * (top - prev)
                elif hi is not None and hi <= top and lo >= prev:
                    in_layer += losses - n * prev
                else:
                    raise ValueError(f"bucket ({lo}, {hi}] straddles a layer edge")
        sev = in_layer / n_reach if n_reach else 0.0
        contrib = maybe_round(in_layer / n_elig, decimals)
        acc += contrib
        layers.append(CensoredLayer(prev, top, in_layer, n_reach, n_elig, sev, n_reach / n_elig, contrib))
        las.append(acc)
        prev = top
    return las, layers


def las_from_distribution(survival: Callable[[float], float], limit: float, steps: int = 20_000) -> float:
    """LAS(H) = integral_0^H S(x) dx, numerically (fitted-curve approach, W&M ch. 11).

    Equivalent to integral x f(x) dx over [0, H] + H x S(H). Simpson's rule.
    """
    if steps % 2:
        steps += 1
    h = limit / steps
    s = survival(0.0) + survival(limit)
    s += 4 * sum(survival((2 * i - 1) * h) for i in range(1, steps // 2 + 1))
    s += 2 * sum(survival(2 * i * h) for i in range(1, steps // 2))
    return s * h / 3


# ---- Deductibles ---------------------------------------------------------------

def loss_elimination_ratio(buckets: Sequence[Bucket], deductible: float) -> float:
    """LER(D) = sum min(X, D) / sum X, ground-up data (W&M Table 11.8)."""
    return limited_losses(buckets, deductible) / sum(b[1] for b in buckets)


def deductible_relativity(ler: float) -> float:
    """Indicated relativity to full coverage = 1 - LER(D)."""
    return 1.0 - ler


def ler_between(losses_at_lower_deductible: Sequence[float], losses_at_higher_deductible: Sequence[float]) -> float:
    """LER moving from a lower to a higher deductible, net-of-deductible data (W&M Table 11.9).

    Use only policies whose deductible is <= the lower one; each list holds
    their net losses restated to the lower / higher deductible.
    """
    lo = sum(losses_at_lower_deductible)
    return (lo - sum(losses_at_higher_deductible)) / lo


def ler_from_distribution(survival: Callable[[float], float], deductible: float, mean: float, steps: int = 20_000) -> float:
    """LER(D) = LAS(D) / E[X] for a fitted distribution."""
    return las_from_distribution(survival, deductible, steps) / mean


# ---- Excess layers: complements of credibility (W&M ch. 12) -------------------

def excess_complement_ilf(losses_capped_at_attachment: float, ilf_attachment: float, ilf_top: float) -> float:
    """C = L_A x (ILF(A+L) / ILF(A) - 1)."""
    return losses_capped_at_attachment * (ilf_top / ilf_attachment - 1.0)


def excess_complement_lower_limits(losses_capped_at_d: float, ilf_d: float, ilf_attachment: float, ilf_top: float) -> float:
    """C = L_d x (ILF(A+L) - ILF(A)) / ILF(d)."""
    return losses_capped_at_d * (ilf_top - ilf_attachment) / ilf_d


def excess_complement_limits(
    premium_by_limit: Sequence[float],
    ilf_by_limit: Sequence[float],
    limits: Sequence[float],
    loss_ratio: float,
    attachment: float,
    ilf_attachment: float,
    ilf_top: float,
    top: float,
) -> tuple[float, list[float]]:
    """Limits analysis: C = LR x sum_{d > A} P_d x (ILF(min(d, A+L)) - ILF(A)) / ILF(d) (W&M Table 12.7).

    Returns (complement, share of each limit's losses in the layer).
    """
    shares = []
    total = 0.0
    for p, ilf_d, d in zip(premium_by_limit, ilf_by_limit, limits):
        if d <= attachment:
            share = 0.0
        else:
            share = ((ilf_d if d <= top else ilf_top) - ilf_attachment) / ilf_d
        shares.append(share)
        total += loss_ratio * p * share
    return total, shares


# ---- Insurance to value and coinsurance (W&M ch. 11) ---------------------------

def rate_per_unit_of_insurance(
    frequency: float,
    loss_sizes: Sequence[float],
    probabilities: Sequence[float],
    face: float,
    unit: float = 1_000.0,
) -> float:
    """Rate = f x E[min(L, F)] / F, per ``unit`` of insurance (W&M Tables 11.12-11.14)."""
    expected = sum(min(x, face) * p for x, p in zip(loss_sizes, probabilities))
    return frequency * expected / face * unit


def coinsurance(loss: float, face: float, value: float, requirement: float) -> tuple[float, float, float]:
    """Indemnity and penalty under a coinsurance clause (W&M ch. 11).

    a = min(F / cV, 1); I = min(L x a, F, L); penalty e = min(L, F) - I when L < cV, else 0.
    Returns (apportionment ratio, indemnity, penalty).
    """
    cv = requirement * value
    a = min(face / cv, 1.0)
    indemnity = min(loss * a, face, loss)
    penalty = (min(loss, face) - indemnity) if loss < cv else 0.0
    return a, indemnity, max(penalty, 0.0)
