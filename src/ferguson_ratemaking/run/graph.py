"""Steps, what each one needs, and a cache keyed by content.

A step's key is the hash of the engine's code, the step's name and the content
of everything it uses. Same key, same answer, so it is never computed twice, and
a changed input or judgment recomputes exactly the steps that depend on it. If a
recomputed step comes out the same, the steps after it are not redone either.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd


class StepFailed(RuntimeError):
    """A step could not be computed. Says which one; the cause is attached."""


@dataclass(frozen=True)
class Step:
    name: str
    compute: Callable[[Mapping[str, Any]], Any]  # sees only what it names in ``needs``
    needs: tuple[str, ...]
    title: str = ""


@dataclass(frozen=True)
class Event:
    step: str
    action: str  # computed | reused
    key: str


class Graph:
    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = {s.name: s for s in steps}
        if len(self.steps) != len(steps):
            names = [s.name for s in steps]
            raise ValueError(f"two steps are named {next(n for n in names if names.count(n) > 1)}")

    def order(self, wanted: Sequence[str], given: Mapping[str, Any]) -> list[str]:
        """Steps needed for ``wanted``, each after what it uses."""
        out: list[str] = []
        state: dict[str, int] = {}

        def visit(name: str, asked_by: str) -> None:
            if name in given or state.get(name) == 2:
                return
            if name not in self.steps:
                raise KeyError(f"'{asked_by}' needs '{name}', which is neither an input nor a step")
            if state.get(name) == 1:
                raise ValueError(f"'{name}' depends on itself through '{asked_by}'")
            state[name] = 1
            for n in self.steps[name].needs:
                visit(n, name)
            state[name] = 2
            out.append(name)

        for w in wanted:
            visit(w, "the request")
        return out

    def downstream(self, changed: Sequence[str]) -> list[str]:
        """Every step that uses any of ``changed``, directly or through others."""
        hit = set(changed)
        grew = True
        while grew:
            more = {s.name for s in self.steps.values() if s.name not in hit and hit & set(s.needs)}
            grew = bool(more)
            hit |= more
        return [n for n in self.steps if n in hit - set(changed)]


class Cache:
    """Results by key, shared between runs so a scenario reuses what it can."""

    def __init__(self) -> None:
        self._results: dict[str, tuple[Any, str]] = {}

    def __len__(self) -> int:
        return len(self._results)

    def get(self, key: str) -> tuple[Any, str] | None:
        return self._results.get(key)

    def put(self, key: str, value: Any, content: str) -> None:
        self._results[key] = (value, content)


def evaluate(graph: Graph, wanted: Sequence[str], given: Mapping[str, Any], cache: Cache,
             hashes: dict[str, str] | None = None) -> tuple[dict[str, Any], dict[str, str], list[Event]]:
    """(values, content hash of each, log). ``hashes`` may carry known hashes of the inputs."""
    values, content, log = dict(given), dict(hashes or {}), []
    for name in graph.order(wanted, given):
        step = graph.steps[name]
        for n in step.needs:
            if n not in content:
                content[n] = content_hash(values[n])
        key = _sha("step", engine_version(), name, *(f"{n}={content[n]}" for n in sorted(step.needs)))
        found = cache.get(key)
        if found is None:
            try:
                value = step.compute({n: values[n] for n in step.needs})
            except StepFailed:
                raise
            except Exception as e:
                raise StepFailed(f"{step.title or name}: {e}") from e
            found = (value, content_hash(value))
            cache.put(key, *found)
            log.append(Event(name, "computed", key))
        else:
            log.append(Event(name, "reused", key))
        values[name], content[name] = found
    for n in given:
        if n not in content:
            content[n] = content_hash(given[n])
    return values, content, log


# ---- content hashes --------------------------------------------------------------

def _sha(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        b = p.encode()
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def content_hash(x: Any) -> str:
    """The same content always gives the same hash, on any machine."""
    if x is None or isinstance(x, (bool, np.bool_)):
        return _sha("v", repr(None if x is None else bool(x)))
    if isinstance(x, (int, np.integer)):
        return _sha("n", repr(int(x)))
    if isinstance(x, (float, np.floating)):
        f = float(x)
        return _sha("n", "nan" if math.isnan(f) else repr(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f))
    if isinstance(x, str):
        return _sha("s", x)
    if isinstance(x, (datetime, date, pd.Timestamp, np.datetime64)):
        return _sha("d", pd.Timestamp(x).isoformat())
    if x is pd.NaT or x is pd.NA:
        return _sha("v", "None")
    if isinstance(x, pd.DataFrame):
        parts = []
        for c in x.columns:
            s = x[c]
            if s.dtype == object or isinstance(s.dtype, pd.StringDtype):
                s = s.astype(object).map(lambda v: "\0" if v is None or v is pd.NA or v != v else f"{'str' if isinstance(v, str) else type(v).__name__}:{v}")  # numpy text is text
            elif pd.api.types.is_datetime64_any_dtype(s):
                s = s.astype("datetime64[ns]")
            parts.append(f"{c}:{hashlib.sha256(pd.util.hash_pandas_object(s, index=False).to_numpy().tobytes()).hexdigest()}")
        return _sha("frame", str(len(x)), *parts)
    if isinstance(x, pd.Series):
        return _sha("series", content_hash(x.to_frame("v")))
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return _sha("array", str(x.shape), *(content_hash(v) for v in x.reshape(-1).tolist()))
        return _sha("array", str(x.shape), x.dtype.str, hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest())
    if isinstance(x, Mapping):
        return _sha("map", *(content_hash(k) + content_hash(v) for k, v in x.items()))
    if isinstance(x, (list, tuple, range)):
        return _sha("list", *map(content_hash, x))
    if isinstance(x, (set, frozenset)):
        return _sha("set", *sorted(map(content_hash, x)))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = [f for f in dataclasses.fields(x) if not f.name.startswith("_")]
        return _sha("object", type(x).__name__, *(f"{f.name}={content_hash(getattr(x, f.name))}" for f in fields))
    if hasattr(x, "content"):  # objects that say what they hold
        return _sha("object", type(x).__name__, content_hash(x.content()))
    raise TypeError(f"cannot fingerprint a {type(x).__name__}")


@lru_cache(maxsize=1)
def engine_version() -> str:
    """Hash of the engine's own source, so a code change can never pass for the same calculation."""
    root = Path(__file__).resolve().parents[1]
    files = sorted(p for p in root.rglob("*.py") if "synth" not in p.relative_to(root).parts)
    return _sha(*(f"{p.relative_to(root).as_posix()}\n{p.read_text(encoding='utf-8')}" for p in files))[:16]
