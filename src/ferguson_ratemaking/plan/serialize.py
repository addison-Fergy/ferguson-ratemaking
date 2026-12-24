"""Save a version 2 plan as JSON and load it back exactly.

The file is plain data (no code), readable, and carries a format tag. Fields
left at their default are omitted. ``fingerprint`` identifies a plan by its
content, so a stored run can say exactly which rates it used.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, fields, is_dataclass
from datetime import date
from typing import Any

from .expressions import Agg, Attr, Const, Fn, IsLinked, Look, Ref
from .model import Assignment, Calculation, Entity, Plan, Rounding, Step
from .tables import Band, Key, Table

FORMAT = "ferguson.rating-plan/2"
_TYPES = {
    "plan": Plan, "entity": Entity, "table": Table, "key": Key, "band": Band, "calculation": Calculation,
    "assignment": Assignment, "step": Step, "rounding": Rounding, "const": Const, "field": Attr, "result": Ref,
    "lookup": Look, "function": Fn, "aggregate": Agg, "is_linked": IsLinked,
}
_NAMES = {c: n for n, c in _TYPES.items()}


def _encode(x: Any) -> Any:
    if is_dataclass(x):
        out: dict[str, Any] = {"is": _NAMES[type(x)]}
        for f in fields(x):
            v = getattr(x, f.name)
            if f.init and (f.default is MISSING or v is not f.default and (v != f.default or type(v) is not type(f.default))):
                out[f.name] = _encode(v)
        return out
    if isinstance(x, (tuple, list)):
        return [_encode(v) for v in x]
    if isinstance(x, date):
        return {"is": "date", "value": x.isoformat()}
    if hasattr(x, "item"):  # numpy number
        x = x.item()
    if x is None or isinstance(x, (str, bool, int, float)):
        return x
    raise TypeError(f"cannot save {x!r} in a plan")


def _decode(x: Any) -> Any:
    if isinstance(x, list):
        return tuple(_decode(v) for v in x)
    if isinstance(x, dict):
        kind = x.get("is")
        if kind == "date":
            return date.fromisoformat(x["value"])
        if kind not in _TYPES:
            raise ValueError(f"unknown item in plan file: {kind!r}")
        cls = _TYPES[kind]
        known = {f.name for f in fields(cls) if f.init}
        extra = set(x) - known - {"is"}
        if extra:
            raise ValueError(f"unknown {kind} setting in plan file: {', '.join(sorted(extra))}")
        return cls(**{k: _decode(v) for k, v in x.items() if k != "is"})
    return x


encode, decode = _encode, _decode


def register(types: dict[str, type]) -> None:
    """Let other plain dataclasses that hold plan pieces, such as a draft, be saved the same way."""
    _TYPES.update(types)
    _NAMES.update({c: n for n, c in types.items()})


def to_dict(plan: Plan) -> dict:
    return {"format": FORMAT, "plan": _encode(plan)}


def from_dict(d: dict) -> Plan:
    if d.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file (format is {d.get('format')!r})")
    plan = _decode(d["plan"])
    if not isinstance(plan, Plan):
        raise ValueError("the file does not hold a plan")
    return plan


def dumps(plan: Plan, indent: int | None = 1) -> str:
    return json.dumps(to_dict(plan), indent=indent, allow_nan=False)


def loads(text: str) -> Plan:
    return from_dict(json.loads(text))


def fingerprint(plan: Plan) -> str:
    """SHA-256 of the plan's content: equal plans, equal fingerprints."""
    canonical = json.dumps(to_dict(plan), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
