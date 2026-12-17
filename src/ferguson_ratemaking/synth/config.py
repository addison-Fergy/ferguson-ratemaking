"""Generator step 1: configure a carrier.

Two files describe a synthetic carrier and nothing else is needed to rebuild it:

* a **line template** (``templates/<name>.json``): what is true of the line of
  business, such as rated units, coverages, rating variables, their target mix
  and how they move together. Adding a line means adding a template, not code.
* a **carrier file** (``carriers/<name>.json``): the company's own choices, such
  as state, size, history, growth, retention, rate changes, term mix and the
  random seed.

``load_carrier`` reads a carrier file, finds its template and validates both.
Every problem is reported at once so a bad file can be fixed in one pass.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

UNITS = ("policy", "driver", "vehicle")

#: Carrier sizes the generator is tested across. A 500-policy carrier sees a few
#: dozen claims a year (barely credible); 500,000 policies is fully credible.
SIZE_LADDER = (500, 2_000, 5_000, 20_000, 100_000, 500_000)


class ConfigError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("invalid configuration:\n- " + "\n- ".join(problems))


@dataclass(frozen=True)
class Variable:
    name: str
    unit: str
    levels: list[str]
    target: list[float]
    source: str
    order: list[str]
    loadings: dict[str, float] = field(default_factory=dict)
    note: str | None = None
    eligible: dict[str, Any] | None = None


@dataclass(frozen=True)
class LineTemplate:
    name: str
    line: str
    state: str
    exposure_unit: str
    units: list[str]
    policy_terms_months: list[int]
    coverages: list[dict]
    household: dict
    variables: list[Variable]
    derived: dict
    targets_checked: list[str]
    raw: dict

    def variable(self, name: str) -> Variable:
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(name)


@dataclass(frozen=True)
class CarrierConfig:
    """One fictional company. All fields are plain values so the file round-trips."""

    name: str
    template: str
    state: str
    policies: int                 # policies in force on the first day of history
    years_history: int            # 5 to 15
    history_start: date           # first day of history
    annual_growth: float          # e.g. 0.04 for 4% a year
    retention: float              # share of policies that renew
    rate_changes: int             # past rate changes in the history
    term_mix: dict[int, float]    # months -> share of policies
    seed: int
    label: str = "SYNTHETIC: fictional carrier, not a real company"

    def to_json(self) -> str:
        d = asdict(self)
        d["history_start"] = self.history_start.isoformat()
        d["term_mix"] = {str(k): v for k, v in self.term_mix.items()}
        return json.dumps(d, indent=1) + "\n"

    def resized(self, policies: int, seed: int | None = None) -> "CarrierConfig":
        return replace(self, policies=policies, seed=self.seed if seed is None else seed,
                       name=f"{self.name} ({policies:,} policies)")


# ---- loading --------------------------------------------------------------------

def _template_path(name: str) -> Path:
    p = Path(name)
    if p.suffix == ".json" and p.exists():
        return p
    return Path(str(resources.files("ferguson_ratemaking.synth") / "templates" / f"{name}.json"))


def load_template(name: str) -> LineTemplate:
    path = _template_path(name)
    raw = json.loads(path.read_text())
    variables = [Variable(**{k: v[k] for k in v if k in Variable.__dataclass_fields__}) for v in raw["variables"]]
    t = LineTemplate(name=path.stem, line=raw["line"], state=raw["state"], exposure_unit=raw["exposure_unit"],
                     units=raw["units"], policy_terms_months=raw["policy_terms_months"], coverages=raw["coverages"],
                     household=raw["household"], variables=variables, derived=raw.get("derived", {}),
                     targets_checked=raw.get("targets_checked", []), raw=raw)
    problems = validate_template(t)
    if problems:
        raise ConfigError(problems)
    return t


def carrier_from_dict(d: dict) -> CarrierConfig:
    d = dict(d)
    if isinstance(d.get("history_start"), str):
        d["history_start"] = date.fromisoformat(d["history_start"])
    if isinstance(d.get("term_mix"), dict):
        d["term_mix"] = {int(k): float(v) for k, v in d["term_mix"].items()}
    unknown = set(d) - set(CarrierConfig.__dataclass_fields__)
    missing = {k for k in CarrierConfig.__dataclass_fields__ if k not in d and k != "label"}
    problems = [f"unknown field '{k}'" for k in sorted(unknown)] + [f"missing field '{k}'" for k in sorted(missing)]
    if problems:
        raise ConfigError(problems)
    return CarrierConfig(**d)


def load_carrier(path_or_name: str | Path) -> tuple[CarrierConfig, LineTemplate]:
    p = Path(path_or_name)
    if not p.exists():
        p = Path(str(resources.files("ferguson_ratemaking.synth") / "carriers" / f"{path_or_name}.json"))
    carrier = carrier_from_dict(json.loads(p.read_text()))
    template = load_template(carrier.template)
    problems = validate_carrier(carrier, template)
    if problems:
        raise ConfigError(problems)
    return carrier, template


# ---- validation -----------------------------------------------------------------

def _share(problems: list[str], name: str, x: float) -> None:
    if not 0 <= x <= 1:
        problems.append(f"{name} must be a share between 0 and 1 (got {x})")


def validate_carrier(c: CarrierConfig, t: LineTemplate) -> list[str]:
    p: list[str] = []
    if c.state != t.state:
        p.append(f"state {c.state} does not match template state {t.state}")
    if not 100 <= c.policies <= 2_000_000:
        p.append(f"policies must be between 100 and 2,000,000 (got {c.policies})")
    if not 5 <= c.years_history <= 15:
        p.append(f"years_history must be 5 to 15 (got {c.years_history}); 5 is the usual minimum for an indication")
    if not -0.5 < c.annual_growth < 1:
        p.append(f"annual_growth must be between -50% and +100% (got {c.annual_growth})")
    _share(p, "retention", c.retention)
    if not 0 <= c.rate_changes <= c.years_history:
        p.append(f"rate_changes ({c.rate_changes}) cannot exceed years_history ({c.years_history})")
    bad_terms = set(c.term_mix) - set(t.policy_terms_months)
    if bad_terms:
        p.append(f"term_mix has terms {sorted(bad_terms)} the template does not allow ({t.policy_terms_months})")
    for k, v in c.term_mix.items():
        _share(p, f"term_mix[{k}]", v)
    if abs(sum(c.term_mix.values()) - 1) > 1e-9:
        p.append(f"term_mix shares must add to 1 (got {sum(c.term_mix.values())})")
    if not 0 <= c.seed < 2**63:
        p.append("seed must be a non-negative 64-bit integer")
    return p


def validate_template(t: LineTemplate) -> list[str]:
    p: list[str] = []
    names = [v.name for v in t.variables]
    if len(set(names)) != len(names):
        p.append("variable names must be unique")
    for v in t.variables:
        where = f"variable '{v.name}'"
        if v.unit not in t.units:
            p.append(f"{where}: unit '{v.unit}' is not one of {t.units}")
        if len(v.levels) != len(v.target):
            p.append(f"{where}: {len(v.levels)} levels but {len(v.target)} target shares")
        if any(x < 0 for x in v.target) or abs(sum(v.target) - 1) > 1e-4:
            p.append(f"{where}: target shares must be non-negative and add to 1 (got {sum(v.target):.6f})")
        if sorted(v.order) != sorted(v.levels):
            p.append(f"{where}: order must list exactly the levels")
        if sum(x * x for x in v.loadings.values()) > 1 + 1e-9:
            p.append(f"{where}: squared loadings add to more than 1")
        known = {"household_age", "location", "experience", "vehicle_age"}
        if set(v.loadings) - known:
            p.append(f"{where}: unknown latent factors {sorted(set(v.loadings) - known)}")
    for c in t.coverages:
        _share(p, f"coverage {c['code']} take_up", c["take_up"])
    hh = t.household["levels"]
    if abs(sum(h["vehicle_share"] for h in hh) - 1) > 1e-4:
        p.append("household vehicle shares must add to 1")
    for name in t.targets_checked:
        if name not in names:
            p.append(f"targets_checked names unknown variable '{name}'")
    return p
