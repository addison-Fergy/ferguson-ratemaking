"""Catastrophe loads and the cost of reinsurance.

Three pieces, each independent of line and state: a long-run load for wind
and other weather below the modeled events, modeled average annual loss by
territory, and the net cost of the reinsurance that protects the book.

Whether a state accepts modeled losses, demand surge or reinsurance cost in
rates is a filing question: these functions show each part on its own so a
part can be left out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .audit import Selection, value_of


# ---- excess wind -----------------------------------------------------------------

@dataclass(frozen=True)
class ExcessWindYear:
    year: int
    wind: float
    other: float
    ratio: float  # wind / all other losses
    normal: float  # ratio up to the threshold
    excess: float  # ratio above it


@dataclass(frozen=True)
class ExcessWind:
    years: tuple[ExcessWindYear, ...]
    threshold: float
    average_excess_ratio: float  # to losses other than wind
    factor: float  # on losses with excess wind removed

    def without_excess(self, year: int) -> float:
        """The year's losses with excess wind taken out, ready for ``factor``."""
        y = next(v for v in self.years if v.year == year)
        return y.other * (1.0 + y.normal)


def excess_wind(
    wind: Mapping[int, float], other: Mapping[int, float], *, threshold: float | Selection | None = None, minimum_years: int = 20
) -> ExcessWind:
    """Spread the bad wind years over a long history.

    Each year's wind losses are compared with its other losses. The part of
    the ratio above ``threshold`` is excess; the average excess over all years
    is loaded back into every year. The default threshold is the long-run
    average ratio, as common as any but still a selection. Use 20 or more years:
    ``minimum_years`` guards against fewer.
    """
    years = sorted(wind)
    if set(wind) != set(other):
        raise ValueError("wind and other losses must cover the same years")
    if len(years) < minimum_years:
        raise ValueError(f"{len(years)} years is too short for a wind load: {minimum_years} are needed")
    if any(other[y] <= 0 for y in years):
        raise ValueError("a year has no other losses to compare wind with")
    ratio = {y: wind[y] / other[y] for y in years}
    t = sum(ratio.values()) / len(years) if threshold is None else value_of(threshold)
    rows = tuple(ExcessWindYear(y, wind[y], other[y], ratio[y], min(ratio[y], t), max(ratio[y] - t, 0.0)) for y in years)
    excess = sum(r.excess for r in rows) / len(rows)
    normal = sum(r.normal for r in rows) / len(rows)
    return ExcessWind(rows, t, excess, 1.0 + excess / (1.0 + normal))


# ---- modeled losses --------------------------------------------------------------

@dataclass(frozen=True)
class ModeledTerritory:
    territory: str
    exposure: float
    modeled: Mapping[str, float]  # average annual loss by peril, as the model gives it
    loss: float  # with demand surge and growth
    lae: float
    pure_premium: float  # loss and LAE per exposure
    share: float  # of the state's modeled loss and LAE


@dataclass(frozen=True)
class ModeledCatastrophe:
    territories: tuple[ModeledTerritory, ...]
    loss_and_lae: float
    pure_premium: float


def modeled_catastrophe(
    average_annual_loss: Mapping[str, Mapping[str, float]],
    exposure: Mapping[str, float],
    *,
    demand_surge: Mapping[str, float] | float = 0.0,
    lae_ratio: float | Selection = 0.0,
    growth: float = 1.0,
) -> ModeledCatastrophe:
    """Catastrophe pure premium by territory from a vendor model's average annual loss.

    ``average_annual_loss[territory][peril]``. ``demand_surge`` is the extra
    cost of rebuilding after a large event, one figure or by peril: leave it
    at 0 when the model run already includes it. ``growth`` brings insured
    values from the model's date to the rate period.
    """
    if set(average_annual_loss) - set(exposure):
        raise ValueError(f"no exposure for {sorted(set(average_annual_loss) - set(exposure))}")
    missing = sorted(set(exposure) - set(average_annual_loss))
    if missing:
        raise ValueError(f"no modeled loss for {missing}: give 0 if that is the answer")

    def surge(peril: str) -> float:
        if isinstance(demand_surge, Mapping):
            if peril not in demand_surge:
                raise ValueError(f"no demand surge given for '{peril}'")
            return demand_surge[peril]
        return demand_surge
    rows = []
    for t, perils in average_annual_loss.items():
        if any(v < 0 for v in perils.values()):
            raise ValueError(f"territory {t} has a negative modeled loss")
        loss = sum(v * (1.0 + surge(p)) for p, v in perils.items()) * growth
        rows.append((t, perils, loss, loss * value_of(lae_ratio)))
    total = sum(l + e for *_, l, e in rows)
    out = []
    for t, perils, loss, lae in rows:
        if exposure[t] <= 0 and loss > 0:
            raise ValueError(f"territory {t} has modeled losses but no exposure")
        out.append(ModeledTerritory(t, exposure[t], dict(perils), loss, lae, (loss + lae) / exposure[t] if exposure[t] else 0.0,
                                    (loss + lae) / total if total else 0.0))
    return ModeledCatastrophe(tuple(out), total, total / sum(exposure.values()))


# ---- reinsurance -----------------------------------------------------------------

@dataclass(frozen=True)
class Layer:
    """One catastrophe excess of loss layer, per occurrence."""

    name: str
    attachment: float
    limit: float
    premium: float  # for the placed share
    placed: float = 1.0  # share bought
    reinstatement: float = 0.0  # extra premium for a full limit used, as a share of ``premium``
    ceding_commission: float = 0.0  # paid back to the insurer, a share of ``premium``


@dataclass(frozen=True)
class LayerCost:
    layer: Layer
    expected_recovery: float
    expected_reinstatement: float
    net_cost: float  # premium + reinstatement - commission - recovery
    rate_on_line: float


@dataclass(frozen=True)
class ReinsuranceCost:
    layers: tuple[LayerCost, ...]
    net_cost: float
    by_territory: Mapping[str, float]


def layer_recovery(event_loss: float, layer: Layer) -> float:
    return min(max(event_loss - layer.attachment, 0.0), layer.limit) * layer.placed


def net_cost_of_reinsurance(
    layers: Sequence[Layer],
    events: Sequence[tuple[float, float]],
    *,
    allocation: Mapping[str, float] | None = None,
) -> ReinsuranceCost:
    """What reinsurance costs beyond the losses it is expected to pay.

    ``events`` lists (annual rate, loss) from the model's event table.
    Expected recovery = sum of rate x loss in the layer. Reinstatement premium
    is in proportion to limit used. Assumes the layer always has limit left,
    so it slightly overstates recoveries for a layer that can be used up.
    ``allocation`` (for example modeled loss by territory) shares the cost out.
    """
    if any(r < 0 or x < 0 for r, x in events):
        raise ValueError("event rates and losses cannot be negative")
    out = []
    for l in layers:
        if l.limit <= 0 or not 0 < l.placed <= 1:
            raise ValueError(f"layer {l.name}: the limit must be positive and the placed share between 0 and 1")
        recovery = sum(r * layer_recovery(x, l) for r, x in events)
        capacity = l.limit * l.placed
        again = l.premium * l.reinstatement * recovery / capacity
        out.append(LayerCost(l, recovery, again, l.premium * (1.0 - l.ceding_commission) + again - recovery, l.premium / capacity))
    total = sum(c.net_cost for c in out)
    share = {}
    if allocation is not None:
        s = sum(allocation.values())
        if s <= 0:
            raise ValueError("there is nothing to allocate the reinsurance cost by")
        share = {k: total * v / s for k, v in allocation.items()}
    return ReinsuranceCost(tuple(out), total, share)
