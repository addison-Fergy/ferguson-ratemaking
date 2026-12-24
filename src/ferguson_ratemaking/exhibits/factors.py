"""Factor support: current, indicated and selected factors side by side.

A regulator reads this exhibit looking for selections that stray from what the
data shows. Those are flagged here first, and each needs a reason.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .pages import cell_name
from .sheet import Column, Exhibit, exhibit


def _label(level: Any) -> str:
    return cell_name(level) if isinstance(level, tuple) else str(level)


@dataclass(frozen=True)
class FactorSupport:
    exhibit: Exhibit
    flagged: tuple[str, ...]  # levels whose selection is far from the indication
    unexplained: tuple[str, ...]  # flagged, and no reason given
    against_the_indication: tuple[str, ...]  # moved the opposite way


def factor_support(
    name: str,
    current: Mapping[Any, float],
    indicated: Mapping[Any, float],
    selected: Mapping[Any, float],
    *,
    base: Any = None,
    exposure: Mapping[Any, float] | None = None,
    interval: Mapping[Any, tuple[float, float]] | None = None,
    credibility: Mapping[Any, float] | None = None,
    reasons: Mapping[Any, str] | None = None,
    threshold: float = 0.10,
    decimals: int = 3,
    table: str | None = None,
) -> FactorSupport:
    """One rating variable.

    With ``base``, current and indicated factors are restated so that level is
    where the selected factors have it: factors can only be compared on the same
    base. A selection more than ``threshold`` from its indication is flagged,
    and so is one that moves against it. ``table`` is the rating table these
    factors go into, when it has another name than the exhibit.
    """
    levels = list(selected)
    for label, d in (("current", current), ("indicated", indicated)):
        if set(d) != set(selected):
            raise ValueError(f"{name}: the {label} and selected factors are for different levels: {sorted(map(str, set(d) ^ set(selected)))}")
    if base is not None:
        if base not in selected:
            raise ValueError(f"{name}: there is no level '{base}'")
        up = selected[base] / indicated[base]
        interval = None if interval is None else {k: (lo * up, hi * up) for k, (lo, hi) in interval.items()}
        current, indicated = ({k: v * selected[base] / d[base] for k, v in d.items()} for d in (current, indicated))
    reasons = reasons or {}
    rows, flagged, against = [], [], []
    for k in levels:
        c, i, s = current[k], indicated[k], selected[k]
        off = s / i - 1 if i else None  # no losses at all: nothing to divide by, and always worth a reason
        far = off is None or abs(off) > threshold + 1e-12
        wrong = (s - c) * (i - c) < 0 and abs(s / c - 1) > 5e-4
        if far:
            flagged.append(_label(k))
        if wrong:
            against.append(_label(k))
        lo, hi = (interval or {}).get(k, (None, None))
        rows.append({"level": _label(k), "exposure": None if exposure is None else exposure[k], "current": c, "indicated": i, "low": lo, "high": hi,
                     "credibility": None if credibility is None else credibility[k], "selected": s, "change": s / c - 1, "off": off,
                     "flag": "*" if far or wrong else "", "reason": reasons.get(k, "")})
    cols = [Column("level", name, "text"), Column("exposure", "Exposure", "number", 0), Column("current", "Current", "factor", decimals),
            Column("indicated", "Indicated", "factor", decimals), Column("low", "Low", "factor", decimals), Column("high", "High", "factor", decimals),
            Column("credibility", "Credibility", "percent", 0), Column("selected", "Selected", "factor", decimals),
            Column("change", "Selected / current", "percent", 1), Column("off", "Selected / indicated", "percent", 1), Column("flag", "", "text"), Column("reason", "Reason", "text")]
    empty = {c.key for c in cols if all(r[c.key] is None for r in rows)}
    cols = [c for c in cols if c.key not in empty]
    notes = [f"* selected is more than {threshold:.0%} from indicated, or moves the other way"]
    if base is not None:
        notes.append(f"current and indicated factors are restated to the selected factor at {base}")
    e = exhibit(f"Factor support: {name}", f"Factor support, {name}", cols, [{k: v for k, v in r.items() if k not in empty} for r in rows],
                footnotes=notes, facts={"selected": f"rate/{table or name}/{{}}"} | ({} if base is not None else {"current": f"current rate/{table or name}/{{}}"}))
    open_ = tuple(l for l in dict.fromkeys(flagged + against) if not next((v for k, v in reasons.items() if _label(k) == l), ""))
    return FactorSupport(e, tuple(flagged), open_, tuple(against))

