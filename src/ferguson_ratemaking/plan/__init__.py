"""Rating plan format, version 2: whole policies, conditional rules, any rounding.

    from ferguson_ratemaking.plan import Plan, Table, Calculation, rate

``ferguson_ratemaking.textbook.rating_plan`` (version 1) reproduces textbook examples;
``from_v1`` converts one of its plans.
"""
from .builder import Charge, Draft, DraftError, Problem, add_factor, drop_factor
from .convert import from_v1
from .expressions import (
    Agg, Attr, Const, Expr, Fn, IsLinked, Look, Ref, all_of, any_of, eq, ge, greatest, gt, if_, is_in, le, least, lt,
    ne, not_, present, round_to,
)
from .library import PlanLibrary
from .model import (
    DOLLAR, PENNY, Assignment, Calculation, Entity, Plan, Rounding, Step, at_least, plus, start, times,
)
from .rater import Line, MissingField, Rated, RatingError, rate
from .serialize import dumps, fingerprint, from_dict, loads, to_dict
from .tables import ANY, Band, Key, Table, TableError
from .templates import TEMPLATES

__all__ = [n for n in dir() if not n.startswith("_")]
