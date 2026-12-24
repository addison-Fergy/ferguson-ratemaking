"""What differs between two runs, and how far a judgment moves the answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from .filing import FilingRun


@dataclass(frozen=True)
class Comparison:
    choices: Mapping[str, tuple[Any, Any]]
    settings: Mapping[str, tuple[Any, Any]]
    data: tuple[str, ...]  # inputs that differ
    steps: tuple[str, ...]  # results that differ
    changes: Mapping[str, tuple[float, float]]  # indicated, credibility weighted and filed, overall and by coverage


def compare(a: FilingRun, b: FilingRun) -> Comparison:
    """What differs between two runs, from the judgments to the filed change."""
    ha, hb = a.output_hashes(), b.output_hashes()

    def headline(r: FilingRun) -> dict[str, float]:
        out = {f"{k}, overall": v for k, v in r["overall change"].items()}
        for c in r.settings.coverages:
            out[f"indicated, {c}"], out[f"filed, {c}"] = (
                r[f"indication/{c}"].indicated_change,
                float(r[f"filed/{c}"].value),
            )
        return out

    x, y = headline(a), headline(b)
    return Comparison(
        {
            k: (a.choices[k].value, b.choices[k].value)
            for k in a.choices
            if k in b.choices and a.choices[k].value != b.choices[k].value
        },
        {
            k: (getattr(a.settings, k), getattr(b.settings, k))
            for k in a.settings.__dataclass_fields__
            if getattr(a.settings, k) != getattr(b.settings, k)
        },
        tuple(k for k in a._given if not k.startswith(("choice.", "settings.")) and a._hashes[k] != b._hashes.get(k)),
        tuple(k for k in ha if hb.get(k) != ha[k]),
        {k: (x[k], y[k]) for k in x if k in y},
    )


def sensitivity(run: FilingRun, choice: str, alternatives: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """The overall change under each alternative, everything else unchanged."""
    return {label: run.choose(choice, v, "sensitivity test")["overall change"] for label, v in alternatives.items()}
