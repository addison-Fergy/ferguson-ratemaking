"""Expressions: the small rule language a rating plan is written in.

An expression is data, not code, so a plan can be saved, compared, hashed and
printed. It says where a number (or a code, or a yes/no) comes from:

* ``Const(1.05)``                a fixed value
* ``Attr("territory")``          a field on the record being rated, or on any
                                 record above it (vehicle, then policy). Dots
                                 follow a link or a nested mapping
                                 (``rated_driver.age``) and ``{coverage}`` is
                                 replaced by the coverage being rated.
* ``Ref("class factor")``        a result calculated earlier in the plan
* ``Look("territory factor")``   a value from one of the plan's tables
* ``Fn("mul", (a, b))``          arithmetic, comparisons, logic
* ``Agg("max", "driver", x)``    a total, count, maximum... over child records
* ``IsLinked("rated_driver")``   is this record the one a link points to?

``+ - * /`` work between expressions. Comparisons use the helper functions
(``eq``, ``lt``, ``all_of``...) because ``==`` on data must mean "same data".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union

ARITHMETIC = ("add", "sub", "mul", "div", "min", "max", "pow", "abs", "floor", "ceil", "ln", "exp", "round")
COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge", "in")
LOGIC = ("and", "or", "not", "if", "present")
AGGREGATES = ("sum", "product", "min", "max", "mean", "count", "any", "all")


class _Ops:
    def __add__(self, o): return Fn("add", (self, as_expr(o)))
    def __radd__(self, o): return Fn("add", (as_expr(o), self))
    def __sub__(self, o): return Fn("sub", (self, as_expr(o)))
    def __rsub__(self, o): return Fn("sub", (as_expr(o), self))
    def __mul__(self, o): return Fn("mul", (self, as_expr(o)))
    def __rmul__(self, o): return Fn("mul", (as_expr(o), self))
    def __truediv__(self, o): return Fn("div", (self, as_expr(o)))
    def __rtruediv__(self, o): return Fn("div", (as_expr(o), self))


@dataclass(frozen=True)
class Const(_Ops):
    value: Any


@dataclass(frozen=True)
class Attr(_Ops):
    """A field on the record or on a record above it. Blank (None) counts as missing."""

    name: str
    default: Any = None  # None: a missing field is an error


@dataclass(frozen=True)
class Ref(_Ops):
    """A result calculated earlier: a subtotal in this calculation, or an earlier
    calculation on this record or a record above it.

    ``coverage`` reads another coverage's result; left as None it reads the
    coverage being rated (or the single result when there is none).
    """

    name: str
    coverage: str | None = None


@dataclass(frozen=True)
class Look(_Ops):
    """A table lookup. ``keys`` overrides where the table's keys are read from."""

    table: str
    keys: tuple["Expr", ...] | None = None


@dataclass(frozen=True)
class Fn(_Ops):
    op: str
    args: tuple["Expr", ...]

    def __post_init__(self) -> None:
        if self.op not in ARITHMETIC + COMPARISONS + LOGIC:
            raise ValueError(f"unknown function {self.op!r}")


@dataclass(frozen=True)
class Agg(_Ops):
    """Aggregate ``value`` over the ``over`` records below this one (at any depth), or
    over coverages with ``over="coverage"``. ``where`` filters. Over no records the
    result is ``empty``, or if that is None: 0 for sum and count, 1 for product,
    False for any, True for all, and an error for min, max and mean."""

    op: str
    over: str
    value: "Expr" = Const(1)
    where: "Expr | None" = None
    empty: Any = None

    def __post_init__(self) -> None:
        if self.op not in AGGREGATES:
            raise ValueError(f"unknown aggregate {self.op!r}")


@dataclass(frozen=True)
class IsLinked(_Ops):
    link: str


Expr = Union[Const, Attr, Ref, Look, Fn, Agg, IsLinked]
EMPTY = {"sum": 0.0, "count": 0, "product": 1.0, "any": False, "all": True}


def as_expr(x: Any) -> Expr:
    return x if isinstance(x, _Ops) else Const(x)


def _fn(op: str):
    def make(*args: Any) -> Fn:
        return Fn(op, tuple(as_expr(a) for a in args))
    make.__name__ = op
    return make


eq, ne, lt, le, gt, ge = (_fn(o) for o in ("eq", "ne", "lt", "le", "gt", "ge"))
all_of, any_of, not_ = _fn("and"), _fn("or"), _fn("not")
if_, present, round_to = _fn("if"), _fn("present"), _fn("round")
least, greatest = _fn("min"), _fn("max")


def is_in(x: Any, *options: Any) -> Fn:
    return Fn("in", (as_expr(x), *(as_expr(o) for o in options)))


def children(e: Expr) -> tuple[Expr, ...]:
    """The expressions directly inside ``e``."""
    if isinstance(e, Fn):
        return e.args
    if isinstance(e, Look):
        return e.keys or ()
    if isinstance(e, Agg):
        return (e.value,) + ((e.where,) if e.where is not None else ())
    return ()
