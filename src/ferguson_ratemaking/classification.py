"""Univariate rating factor (relativity) indications (W&M ch. 9; Appendix E).

Two approaches for one rating variable at a time. Both credibility-weight
the indication against a complement, rebase to the base level, and report
the premium effect of moving from current to selected relativities, which
the base rate must offset to stay revenue neutral (W&M ch. 14).
Univariate methods ignore correlation between rating variables; GLMs
(W&M ch. 10) address that and are out of scope here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .audit import Selection, value_of
from .credibility import square_root_credibility
from .implementation import weighted_average
from .rounding import maybe_round


@dataclass(frozen=True)
class RelativityRow:
    level: str
    indicated: float  # pure premium approach: relativity to the total; LR approach: indicated change
    credibility: float
    credibility_weighted: float
    at_base: float  # credibility-weighted indicated relativity rebased to the base level


@dataclass(frozen=True)
class RelativityResult:
    rows: tuple[RelativityRow, ...]
    current_average: float  # weighted average current relativity
    weights: tuple[float, ...]


def pure_premium_relativities(
    levels: Sequence[str],
    exposures: Sequence[float],
    losses: Sequence[float],
    current: Sequence[float],
    full_credibility_exposures: float | Selection,
    base_level: str,
    decimals: int | None = None,
) -> RelativityResult:
    """Pure premium approach (W&M Appendix E, Pure Premium exhibit).

    Indicated relativity = level pure premium / total pure premium.
    Complement = current relativity normalized to an exposure-weighted average of 1.00.
    ``decimals`` rounds pure premiums before dividing, as the exhibit does (cents: 2).
    """
    total_pp = maybe_round(sum(losses) / sum(exposures), decimals)
    cur_avg = weighted_average(current, exposures)
    rows = []
    for lv, x, l, c in zip(levels, exposures, losses, current):
        ind = maybe_round(l / x, decimals) / total_pp
        z = square_root_credibility(x, full_credibility_exposures)
        rows.append((lv, ind, z, z * ind + (1 - z) * c / cur_avg))
    base_cw = next(cw for lv, _, _, cw in rows if lv == base_level)
    return RelativityResult(
        tuple(RelativityRow(lv, ind, z, cw, cw / base_cw) for lv, ind, z, cw in rows),
        cur_avg, tuple(exposures),
    )


def loss_ratio_relativities(
    levels: Sequence[str],
    premium_at_current_rates: Sequence[float],
    losses: Sequence[float],
    claim_counts: Sequence[float],
    current: Sequence[float],
    full_credibility_claims: float | Selection,
    base_level: str,
    complement_change: float = 0.0,
    decimals: int | None = None,
) -> RelativityResult:
    """Loss ratio approach (W&M Appendix E, Loss Ratio exhibit).

    Indicated change = level loss ratio / total loss ratio - 1, credibility
    weighted against ``complement_change`` (usually no change), applied to the
    current relativity, then rebased. ``decimals`` rounds loss ratios before
    dividing, as the exhibit does (0.1%: 3).
    """
    total_lr = maybe_round(sum(losses) / sum(premium_at_current_rates), decimals)
    rows = []
    for lv, p, l, n, c in zip(levels, premium_at_current_rates, losses, claim_counts, current):
        ind = maybe_round(l / p, decimals) / total_lr - 1.0
        z = square_root_credibility(n, full_credibility_claims)
        cw_change = z * ind + (1 - z) * complement_change
        rows.append((lv, ind, z, (1 + cw_change) * c))
    base = next(rel for lv, _, _, rel in rows if lv == base_level)
    return RelativityResult(
        tuple(RelativityRow(lv, ind, z, rel, rel / base) for lv, ind, z, rel in rows),
        weighted_average(current, premium_at_current_rates), tuple(premium_at_current_rates),
    )


def relativity_change_with_offbalance(
    current: Sequence[float], selected: Sequence[float], weights: Sequence[float]
) -> tuple[list[float], float, list[float]]:
    """Premium effect of new relativities and the revenue-neutral change by level.

    Returns (change by level, overall change, change by level after the base rate offset).
    Overall change = weighted average of (selected / current) - 1 (W&M App. E col. 11-13).
    ``weights`` must be premium at current rates (or exposures x current
    relativity as a proxy). Plain exposure weights give the wrong overall change.
    """
    changes = [s / c - 1.0 for s, c in zip(selected, current)]
    overall = weighted_average([1 + ch for ch in changes], weights) - 1.0
    after = [(1 + ch) / (1 + overall) - 1.0 for ch in changes]
    return changes, overall, after


# ---- One-way approaches without credibility (W&M ch. 9) ----------------------

@dataclass(frozen=True)
class OneWay:
    levels: tuple[str, ...]
    statistic: tuple[float, ...]  # pure premium or loss ratio by level
    total_statistic: float
    to_total: tuple[float, ...]  # PP: PP / total PP. LR: indicated change factor LR / total LR
    indicated: tuple[float, ...]  # PP: same as to_total. LR: current x change factor
    at_base: tuple[float, ...]


def one_way_pure_premium(
    levels: Sequence[str],
    exposures: Sequence[float],
    losses: Sequence[float],
    base_level: str,
    decimals: int | None = None,
    relativity_decimals: int | None = None,
) -> OneWay:
    """Pure premium approach (W&M Table 9.9; adjusted version Table 9.14).

    Pass adjusted exposures (:func:`adjusted_exposures`) for the adjusted pure
    premium approach. ``decimals`` rounds pure premiums (cents: 2) and
    ``relativity_decimals`` the relativity to total (4) before rebasing, as the
    exhibits do.
    """
    pp = [maybe_round(l / x, decimals) for l, x in zip(losses, exposures)]
    tot = maybe_round(sum(losses) / sum(exposures), decimals)
    rel = [maybe_round(p / tot, relativity_decimals) for p in pp]
    b = rel[list(levels).index(base_level)]
    return OneWay(tuple(levels), tuple(pp), tot, tuple(rel), tuple(rel), tuple(r / b for r in rel))


def one_way_loss_ratio(
    levels: Sequence[str],
    premium_at_current_rates: Sequence[float],
    losses: Sequence[float],
    current: Sequence[float],
    base_level: str,
    decimals: int | None = None,
) -> OneWay:
    """Loss ratio approach (W&M Table 9.11): indicated = current x LR_i / LR_total.

    Premium must be at current rate level by level (extension of exposures is best).
    """
    lr = [maybe_round(l / p, decimals) for l, p in zip(losses, premium_at_current_rates)]
    tot = maybe_round(sum(losses) / sum(premium_at_current_rates), decimals)
    chg = [x / tot for x in lr]
    ind = [c * f for c, f in zip(current, chg)]
    b = ind[list(levels).index(base_level)]
    return OneWay(tuple(levels), tuple(lr), tot, tuple(chg), tuple(ind), tuple(i / b for i in ind))


def adjusted_exposures(
    exposures_by_other_level: Sequence[Sequence[float]],
    other_relativities: Sequence[float],
    decimals: int | None = None,
) -> tuple[list[float], list[float]]:
    """Exposures adjusted by the exposure-weighted average relativity of another variable (W&M Table 9.13).

    ``exposures_by_other_level[j][i]``: exposures in level j of the other variable
    and level i of the variable being analyzed. Returns (average other
    relativity by level i, adjusted exposures by level i). ``decimals`` rounds
    the average relativity before multiplying (the exhibit uses 4).
    For several other variables, multiply their averages cell by cell first.
    """
    n = len(exposures_by_other_level[0])
    tot = [sum(row[i] for row in exposures_by_other_level) for i in range(n)]
    avg = [maybe_round(sum(r * row[i] for r, row in zip(other_relativities, exposures_by_other_level)) / tot[i], decimals)
           for i in range(n)]
    return avg, [t * a for t, a in zip(tot, avg)]


def normalize_to_average(relativities: Sequence[float], weights: Sequence[float]) -> list[float]:
    """Rescale so the weighted average relativity is 1.00 (W&M ch. 9, for comparing sets).

    For loss-ratio-based sets, weight by premium at base level for the variable
    (premium / current relativity), per W&M.
    """
    avg = weighted_average(relativities, weights)
    return [r / avg for r in relativities]


# ---- Minimum bias and sequential analysis (W&M ch. 10) -------------------------

@dataclass(frozen=True)
class SequentialStep:
    """One rating factor in a sequential (one-at-a-time) analysis, as in a CDI
    class plan Exhibit 4: each factor's indication is measured against the pure
    premium already explained by the factors analyzed before it."""
    distribution: tuple[float, ...]
    average_loss: tuple[float, ...]
    indicated: tuple[float, ...]  # actual / expected pure premium
    credibility: tuple[float, ...]
    balanced_current: tuple[float, ...]  # complement
    credibility_weighted: tuple[float, ...]
    average_current: float
    average_proposed: float
    balanced_proposed: tuple[float, ...]

    @property
    def offbalance(self) -> float:
        """Premium change from the factor alone, on these weights (W&M Table 14.8 fallback)."""
        return self.average_proposed / self.average_current


def sequential_step(
    exposures: Sequence[float],
    losses: Sequence[float],
    expected_pure_premium: Sequence[float],
    current: Sequence[float],
    proposed: Sequence[float],
    full_credibility_exposures: float | Selection,
) -> SequentialStep:
    """Indicated relativity = (losses / exposure) / pure premium expected from the
    factors already in the sequence; Z = min(1, sqrt(exposure / full standard));
    complement = current relativity balanced to an exposure-weighted average of
    1; proposed relativities are balanced the same way.

    Exposure weighting is what CDI class plan exhibits use; W&M's revenue-neutral
    off-balance would weight by premium at current rates (see
    ``relativity_change_with_offbalance``).
    """
    total = sum(exposures)
    dist = tuple(e / total for e in exposures)
    avg_loss = tuple(l / e if e else 0.0 for l, e in zip(losses, exposures))
    ind = tuple(a / p if p else 0.0 for a, p in zip(avg_loss, expected_pure_premium))
    z = tuple(square_root_credibility(e, full_credibility_exposures) for e in exposures)
    cur_avg, prop_avg = weighted_average(current, exposures), weighted_average(proposed, exposures)
    bal_cur = tuple(c / cur_avg for c in current)
    cw = tuple(zi * i + (1 - zi) * b for zi, i, b in zip(z, ind, bal_cur))
    return SequentialStep(dist, avg_loss, ind, z, bal_cur, cw, cur_avg, prop_avg,
                          tuple(p / prop_avg for p in proposed))


@dataclass(frozen=True)
class MinimumBias:
    relativities: tuple[tuple[float, ...], ...]  # by variable, normalized to base levels
    base_value: float  # base loss cost after normalization
    raw: tuple[tuple[float, ...], ...]  # last iteration before normalization
    iterations: int
    history: tuple[tuple[tuple[float, ...], ...], ...]  # raw relativities after each full pass
    warnings: tuple[str, ...] = ()  # levels with no losses (relativity 0: group them before filing)


def minimum_bias(
    cells: Sequence[tuple[tuple[int, ...], float, float]],
    level_counts: Sequence[int],
    base_levels: Sequence[int],
    base_value: float = 1.0,
    structure: str = "multiplicative",
    seed: Sequence[Sequence[float]] | None = None,
    max_iter: int = 1000,
    tolerance: float = 1e-10,
    decimals: int | None = None,
    passes: int | None = None,
    method: str = "balance",
) -> MinimumBias:
    """Balance-principle minimum bias (W&M ch. 10; Feldblum & Brosius 2002).

    ``cells``: (level index per variable, exposure, observed loss cost). Solves
    variable by variable so that, for every level of every variable,
    sum(exposure x observed) = sum(exposure x base_value x fitted). For the
    multiplicative structure fitted = product of relativities; for additive
    fitted = sum (base_value then acts as a scale). Variable 0 is solved first,
    using ``seed`` for the others (default: one-way pure premium relativities
    for every variable).

    ``passes=1`` with no seed gives sequential analysis (one pass, order
    dependent). The multiplicative balance principle converges to a Poisson
    GLM with log link and exposure weights (Mildenhall 1999). ``decimals``
    rounds each solved relativity, as hand-worked examples do.

    ``method="average"`` (multiplicative only) solves each relativity as the
    weighted average of observed / (base x other relativities) instead:
    rel_i = sum(w y / (base x other)) / sum(w). With claim counts as weights and
    average severity as ``observed`` this converges to a Gamma GLM with log
    link (Mildenhall 1999), the usual severity model.
    """
    if method not in ("balance", "average"):
        raise ValueError(method)
    _check_cells(cells, level_counts)
    if method == "average" and structure != "multiplicative":
        raise ValueError("method='average' needs the multiplicative structure")
    k = len(level_counts)
    if seed is None:
        seed = []
        for v in range(k):
            tot_l = [0.0] * level_counts[v]
            tot_x = [0.0] * level_counts[v]
            for lv, x, y in cells:
                tot_l[lv[v]] += x * y
                tot_x[lv[v]] += x
            pp = [a / b for a, b in zip(tot_l, tot_x)]
            seed.append([maybe_round(p / pp[base_levels[v]], decimals) for p in pp])
    rel = [list(s) for s in seed]
    history = []
    it = 0
    limit = passes if passes is not None else max_iter
    for it in range(1, limit + 1):
        old = [list(r) for r in rel]
        for v in range(k):
            num = [0.0] * level_counts[v]
            den = [0.0] * level_counts[v]
            for lv, x, y in cells:
                if structure == "multiplicative":
                    other = 1.0
                    for u in range(k):
                        if u != v:
                            other *= rel[u][lv[u]]
                    if method == "balance":
                        num[lv[v]] += x * y
                        den[lv[v]] += x * base_value * other
                    else:
                        num[lv[v]] += x * y / (base_value * other)
                        den[lv[v]] += x
                elif structure == "additive":
                    other = sum(rel[u][lv[u]] for u in range(k) if u != v)
                    num[lv[v]] += x * (y / base_value - other)
                    den[lv[v]] += x
                else:
                    raise ValueError(structure)
            rel[v] = [maybe_round(n / d, decimals) for n, d in zip(num, den)]
        history.append(tuple(tuple(r) for r in rel))
        if passes is None and max(abs(a - b) for r0, r1 in zip(old, rel) for a, b in zip(r0, r1)) < tolerance:
            break
    if structure == "multiplicative":
        base = base_value
        norm = []
        for v in range(k):
            b = rel[v][base_levels[v]]
            base *= b
            norm.append(tuple(maybe_round(x / b, decimals) for x in rel[v]))
    else:
        base = base_value * (1 + sum(rel[v][base_levels[v]] for v in range(k)))
        norm = [tuple(x - rel[v][base_levels[v]] for x in rel[v]) for v in range(k)]
    warn = tuple(f"variable {v} level {i}: no losses, relativity 0"
                 for v in range(k) for i, r in enumerate(norm[v]) if r == 0)
    return MinimumBias(tuple(norm), base, tuple(tuple(r) for r in rel), it, tuple(history), warn)


def _check_cells(cells, level_counts) -> None:
    """Refuse data that would silently give a wrong answer."""
    seen = [[0.0] * n for n in level_counts]
    for lv, x, y in cells:
        if len(lv) != len(level_counts):
            raise ValueError(f"cell {lv} has {len(lv)} levels, expected {len(level_counts)}")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"cell {lv}: weight {x} or observed {y} is not a number")
        if x < 0 or y < 0:
            raise ValueError(f"cell {lv}: negative weight {x} or observed {y}")
        for v, i in enumerate(lv):
            if not 0 <= i < level_counts[v]:
                raise ValueError(f"cell {lv}: level {i} out of range for variable {v}")
            seen[v][i] += x
    empty = [(v, i) for v, w in enumerate(seen) for i, t in enumerate(w) if t == 0]
    if empty:
        raise ValueError(f"levels with no exposure (variable, level): {empty}; drop or group them")


# ---- One-way loss ratio indication by level, as filings show it ---------------

@dataclass(frozen=True)
class LevelIndication:
    loss_ratio: tuple[float, ...]
    credibility: tuple[float, ...]
    credibility_weighted: tuple[float, ...]  # unadjusted LR vs the total unadjusted LR (informational)
    relativity: tuple[float, ...]  # credibility-weighted unadjusted LR / total LR (informational)
    adjusted: tuple[float, ...]  # adjusted, offset LR, credibility-weighted against the overall LR
    indication: tuple[float, ...]
    indicated_relativity: tuple[float, ...]  # (1 + indication) / (1 + total indication)
    total_loss_ratio: float
    total_indication: float


def loss_ratio_indications_by_level(
    losses: Sequence[float],
    premium: Sequence[float],
    credibility_volume: Sequence[float],
    full_credibility: float | Selection,
    premium_adjustment: Sequence[float],
    loss_adjustment: Sequence[float],
    overall_loss_ratio: float,
    variable_expense: float,
    profit: float,
    fixed_ratio: float = 0.0,
    total_premium_adjustment: float | None = None,
    total_loss_adjustment: float | None = None,
) -> LevelIndication:
    """Territory / class loss ratio indications as US filings commonly exhibit them.

    1. LR_i = losses / premium (often unadjusted, ex cat). Z_i = sqrt(volume / full standard).
    2. Adjust: LR_i x loss adjustment (development, trend) / premium adjustment (on-level, trend).
    3. Offset so the statewide total equals the overall (credibility-weighted,
       loaded) LR of the statewide indication.
    4. Credibility-weight the adjusted LR against that overall LR.
    5. Indication_i = (LR_i + fixed ratio) / (1 - V - Q) - 1; relativity to the total.

    ``fixed_ratio`` is any provision added to the loss ratio (fixed expense,
    reinsurance cost). Reproduces Occidental Fire & Casualty NY homeowners
    (SERFF OCCD-133806017) Exhibit EXP-5.
    """
    tl = sum(losses) / sum(premium)
    lr = [l / p for l, p in zip(losses, premium)]
    z = [square_root_credibility(v, full_credibility) for v in credibility_volume]
    cw = [zi * x + (1 - zi) * tl for zi, x in zip(z, lr)]
    tpa = total_premium_adjustment if total_premium_adjustment is not None else weighted_average(premium_adjustment, premium)
    tla = total_loss_adjustment if total_loss_adjustment is not None else weighted_average(loss_adjustment, losses)
    offset = overall_loss_ratio / (tl * tla / tpa)
    adj = [zi * x * la / pa * offset + (1 - zi) * overall_loss_ratio
           for zi, x, la, pa in zip(z, lr, loss_adjustment, premium_adjustment)]
    vplr = 1 - variable_expense - profit
    ind = [(a + fixed_ratio) / vplr - 1 for a in adj]
    tot_ind = (overall_loss_ratio + fixed_ratio) / vplr - 1
    return LevelIndication(tuple(lr), tuple(z), tuple(cw), tuple(c / tl for c in cw), tuple(adj), tuple(ind),
                           tuple((1 + i) / (1 + tot_ind) for i in ind), tl, tot_ind)
