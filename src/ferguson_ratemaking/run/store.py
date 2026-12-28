"""Save a run with everything it used, load it back, and prove it still gives the same numbers.

A saved run is a folder: ``run.json`` (settings, choices with their reasons, the
log, the engine version and a hash of every result) and one compressed CSV per
table. No pickles, so opening a saved run cannot execute anything.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.checks import Check
from ..data.schema import DataException, Loaded, Definitions
from ..plan import serialize
from ..plan.book import Book
from ..plan.model import Plan
from ..modeling.model import RatingModel
from ..plan.tables import Band
from .approvals import Approval
from .choices import Choice, Pick, Selected
from .context import Context
from .factors import FactorStudy
from .filing import ExpenseRule, FilingRun, LogEntry, Settings
from . import methods
from .graph import Cache, Step, engine_version

FORMAT = "ferguson.run/1"


def save_run(run: FilingRun, folder: str | Path) -> Path:
    """Write the finished run into ``folder/<run id>``. The same run is written once."""
    out = Path(folder) / run.id
    if (out / "run.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, t in run.tables.items():
        frame = t.frame if isinstance(t, Loaded) else t
        tables[name] = {"kinds": _write(frame, out / f"{name}.csv.gz")}
        if isinstance(t, Loaded):
            tables[name] |= {"source": t.source, "dropped_columns": list(t.dropped_columns), "exceptions": [vars(e) for e in t.exceptions],
                             "definitions": vars(t.definitions)}
    new = Plan("new factors", tuple(run.new_factors), (), "")
    if run.book is not None:
        with gzip.GzipFile(out / "book.json.gz", "wb", mtime=0) as f:
            f.write(json.dumps(run.book.content(), default=_plain).encode())
    record = {
        "format": FORMAT, "id": run.id, "engine": engine_version(),
        "settings": {f.name: _encode(getattr(run.settings, f.name)) for f in fields(Settings)},
        "choices": [{"name": c.name, "value": _encode(c.value), "source": c.source, "rationale": c.rationale} for c in run.choices.values()],
        "tables": tables, "current_plan": None if run.current_plan is None else serialize.to_dict(run.current_plan),
        "new_plan": None if run.new_plan is None else serialize.to_dict(run.new_plan), "new_factors": serialize.to_dict(new), "studies": [_encode(s) for s in run.studies], "models": {k: m.to_dict() for k, m in run.models.items()},
        "extra_checks": [c.to_dict() for c in run.extra_checks],
        "replaced_steps": [s.name for s in run.replace_steps], "approvals": [vars(a) for a in run.approvals], "context": [vars(x) for x in run.context], "log": [vars(e) for e in run.log],
        "results": run.output_hashes(), "headline": {k: float(v) for k, v in run["overall change"].items()},
    }
    # written last, so a folder with run.json is always complete
    (out / "run.json").write_text(json.dumps(record, indent=1, default=_plain))
    return out


def load_run(folder: str | Path, *, replace_steps: Sequence[Step] = (), cache: Cache | None = None) -> FilingRun:
    """The saved run, ready to use or change. Steps replaced in code must be given again."""
    folder = Path(folder)
    d = json.loads((folder / "run.json").read_text())
    if d.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} folder")
    gone = set(d["replaced_steps"]) - {s.name for s in replace_steps}
    if gone:
        raise ValueError(f"this run used its own version of {', '.join(sorted(gone))}; pass them in replace_steps")
    tables: dict[str, Any] = {}
    for name, t in d["tables"].items():
        frame = _read(folder / f"{name}.csv.gz", t["kinds"])
        tables[name] = frame if "source" not in t else Loaded(name, frame, tuple(
            DataException(**{**e, "examples": tuple(e["examples"]), "rows": tuple(e["rows"])}) for e in t["exceptions"]),
            t["source"], tuple(t["dropped_columns"]), Definitions(**t["definitions"]))
    book = None
    if (folder / "book.json.gz").exists():
        book = Book.from_content(json.loads(gzip.decompress((folder / "book.json.gz").read_bytes())))
    return FilingRun(
        Settings(**{k: _decode(v) for k, v in d["settings"].items()}), tables,
        [Choice(c["name"], _decode(c["value"]), c["source"], c["rationale"]) for c in d["choices"]],
        current_plan=None if d["current_plan"] is None else serialize.from_dict(d["current_plan"]), book=book,
        new_plan=None if d.get("new_plan") is None else serialize.from_dict(d["new_plan"]), new_factors=serialize.from_dict(d["new_factors"]).tables, studies=[_decode(s) for s in d.get("studies", ())],
        models={k: RatingModel.from_dict(m) for k, m in d.get("models", {}).items()}, approvals=[Approval(**a) for a in d.get("approvals", ())],
        extra_checks=[Check.from_dict(c) for c in d["extra_checks"]],
        replace_steps=replace_steps, cache=cache, context=[Context(**_tuples(x)) for x in d.get("context", ())], log=[LogEntry(**_tuples(e)) for e in d["log"]])


@dataclass(frozen=True)
class Replay:
    same: bool
    differs: tuple[str, ...]  # steps whose result is not what was saved
    engine_then: str
    engine_now: str


def replay(folder: str | Path, *, replace_steps: Sequence[Step] = ()) -> Replay:
    """Recompute a saved run from its saved inputs and compare every result."""
    d = json.loads((Path(folder) / "run.json").read_text())
    now = load_run(folder, replace_steps=replace_steps).output_hashes()
    differs = tuple(k for k in dict.fromkeys([*d["results"], *now]) if d["results"].get(k) != now.get(k))
    return Replay(not differs, differs, d["engine"], engine_version())


def _tuples(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}


# ---- plain data ------------------------------------------------------------------

def _plain(x: Any) -> Any:
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(f"cannot save a {type(x).__name__}")


def _encode(x: Any) -> Any:
    if isinstance(x, Pick):
        return {"pick": x.label}
    if isinstance(x, ExpenseRule):
        return {"expense_rule": vars(x)}
    if isinstance(x, methods.INPUTS):
        return {"input": [type(x).__name__, {k: _encode(v) for k, v in vars(x).items()}]}
    if isinstance(x, Selected):
        return {"selected": [x.start.label, _encode(x.by_hand)]}
    if isinstance(x, FactorStudy):
        return {"study": {k: _encode(v) for k, v in vars(x).items()}}
    if isinstance(x, Band):
        return {"band": [x.low, x.high]}
    if isinstance(x, date):
        return {"date": x.isoformat()}
    if isinstance(x, Mapping):
        return {"map": [[_encode(k), _encode(v)] for k, v in x.items()]}
    if isinstance(x, (list, tuple)):
        return {"list": [_encode(v) for v in x]}
    if isinstance(x, np.generic):
        return x.item()
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    raise TypeError(f"cannot save a {type(x).__name__}")


def _decode(x: Any) -> Any:
    if not isinstance(x, dict):
        return x
    (tag, v), = x.items()
    if tag == "input":
        kind = {t.__name__: t for t in methods.INPUTS}[v[0]]
        return kind(**{k: _decode(a) for k, a in v[1].items()})
    return {"pick": lambda: Pick(v), "expense_rule": lambda: ExpenseRule(**v), "date": lambda: date.fromisoformat(v),
            "selected": lambda: Selected(Pick(v[0]), _decode(v[1])), "study": lambda: FactorStudy(**{k: _decode(a) for k, a in v.items()}), "band": lambda: Band(*v),
            "map": lambda: {_decode(a): _decode(b) for a, b in v}, "list": lambda: tuple(_decode(a) for a in v)}[tag]()


def _write(frame: pd.DataFrame, path: Path) -> dict[str, str]:
    kinds, text = {}, {}
    for c in frame.columns:
        s = frame[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            kinds[c], text[c] = "date", s.dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_bool_dtype(s):
            kinds[c], text[c] = "bool", s.astype(int)
        elif pd.api.types.is_integer_dtype(s):
            kinds[c], text[c] = "int", s
        elif pd.api.types.is_float_dtype(s):
            kinds[c], text[c] = "float", s
        else:
            known = s.dropna()
            if len(known) and known.map(lambda v: isinstance(v, (bool, np.bool_))).all():
                kinds[c], text[c] = "flag", s.map(lambda v: str(int(v)), na_action="ignore")  # yes, no or blank
                continue
            odd = [v for v in known.head(1000) if not isinstance(v, str)]
            if odd:
                raise TypeError(f"column '{c}' mixes text with {type(odd[0]).__name__} values")
            kinds[c], text[c] = "text", s
    pd.DataFrame(text).to_csv(path, index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 1})
    return kinds


def _read(path: Path, kinds: Mapping[str, str]) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={c: {"text": str, "flag": str, "date": str, "float": float, "int": np.int64, "bool": np.int64}[k] for c, k in kinds.items()},
                      keep_default_na=False, na_values=[""], float_precision="round_trip")
    for c, k in kinds.items():
        if k == "date":
            raw[c] = pd.to_datetime(raw[c], format="%Y-%m-%d")
        elif k == "bool":
            raw[c] = raw[c].astype(bool)
        elif k == "flag":
            raw[c] = raw[c].astype(object).map({"1": True, "0": False}, na_action="ignore").astype(object).where(raw[c].notna(), None)
        elif k == "text":
            raw[c] = raw[c].astype(object).where(raw[c].notna(), None)
    return raw[list(kinds)]
