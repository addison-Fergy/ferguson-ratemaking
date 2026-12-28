"""The steps of a rate filing, connected.

Data checks, premium at current rates, development, trend, expenses, the
indication by coverage, credibility, the filed change, the proposed rating plan
and the effect on customers. Coverages, periods and dates are settings; every
judgment is a named choice. No line of business or state is built in: a state
formula or another method plugs in as a replacement step.

    run = FilingRun(settings, tables, choices=[...])
    run["indication/BI"].indicated_change
    other = run.choose("loss trend/BI", 0.05, "actuary", "recent quarters")
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cached_property
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from ..data.checks import Check
from ..data.repair import drop_repeated_claims
from ..data.reports import is_report
from ..data.schema import DataException, Loaded
from ..plan.book import Book
from ..plan.model import Plan
from ..modeling.model import RatingModel
from . import approvals as sign_off
from .choices import Choice, Pick, Selected
from .factors import FactorStudy
from .methods import TrendTest, check_inputs, separate_tests, trend_tests
from .results import CoverageIndication, Development, Expenses, GrowthView, Impact, TrendChoice, UltimateYear
from .growth import CALIFORNIA_WINDOWS
from .settings import ExpenseRule, Settings, Sources, standard_choices, year_begins
from .compare import Comparison, compare, sensitivity
from .steps import factor_steps, filing_steps
from .steps_experience import development_averages, term_mix
from .graph import Cache, Event, Graph, Step, content_hash, engine_version, evaluate

# everything here can be imported from this module, wherever it is defined
__all__ = [
    "compare",
    "Comparison",
    "Concern",
    "CoverageIndication",
    "Development",
    "development_averages",
    "ExpenseRule",
    "Expenses",
    "factor_steps",
    "filing_steps",
    "FilingRun",
    "Impact",
    "LogEntry",
    "sensitivity",
    "Settings",
    "Sources",
    "standard_choices",
    "term_mix",
    "TrendChoice",
    "UltimateYear",
]


@dataclass(frozen=True)
class Concern:
    item: str  # "loss trend/BI"
    message: str
    points: float | None = None  # how far the other reading would move the overall change, in share of premium; None when that is not known


MATERIAL = 0.02  # a trend whose other readings move the overall change by less than this does not stop the filing
UNKNOWN = 0.10  # how far a trend could be off when the data gives no other reading: a typical miss on real filings


@dataclass(frozen=True)
class LogEntry:
    when: str
    what: str


class FilingRun:
    """One set of data, settings and choices, and every number that follows from them.

    A run never changes. ``choose``, ``with_settings`` and ``with_tables`` give a
    new run that shares finished work with this one.
    """

    def __init__(
        self,
        settings: Settings,
        tables: Mapping[str, pd.DataFrame | Loaded],
        choices: Iterable[Choice] = (),
        *,
        current_plan: Plan | None = None,
        book: Book | None = None,
        new_plan: Plan | None = None,
        new_factors: Sequence[Any] = (),
        studies: Sequence[FactorStudy] = (),
        models: Mapping[str, RatingModel] | None = None,
        approvals: Sequence[sign_off.Approval] = (),
        extra_checks: Sequence[Check] = (),
        replace_steps: Sequence[Step] = (),
        cache: Cache | None = None,
        log: Sequence[LogEntry] = (),
        clock: Any = None,
    ) -> None:
        self.settings, self.cache = settings, cache if cache is not None else Cache()
        self._clock = clock or (lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.log = tuple(log) or (LogEntry(self._clock(), "run created"),)
        self.sources = Sources.of(tables, settings.method)
        if "rate_changes" not in tables:  # the premium is already at current rates
            tables = {**tables, "rate_changes": pd.DataFrame({"effective_date": pd.to_datetime([]), "change": pd.Series([], dtype=float)})}
        self.year_begins = year_begins(settings, tables)
        check_inputs(
            settings.method, settings.coverages, settings.california, settings.modeled_cat, settings.reinsurance
        )
        self.tables = dict(tables)
        self.reports = tuple(k for k in tables if is_report(k, self.sources.tables))
        self.approvals = tuple(approvals)
        self.studies, self.models = tuple(studies), dict(models or {})
        self.current_plan, self.new_plan = current_plan, new_plan
        _check_studies(self.studies, self.models, self.starting_plan if current_plan is not None else None, new_factors)
        chosen = {
            c.name: c
            for c in (
                *standard_choices(settings, sources=self.sources),
                *(Choice(f"factors/{s.table}", s.default) for s in self.studies),
            )
        }
        for c in choices:
            if c.name not in chosen:
                raise KeyError(f"there is no choice named '{c.name}'")
            chosen[c.name] = c
        self.choices: dict[str, Choice] = chosen
        self.book, self.new_factors = book, tuple(new_factors)
        self.extra_checks, self.replace_steps = tuple(extra_checks), tuple(replace_steps)
        if new_plan is not None:
            odd = set(new_plan.coverages) ^ set(current_plan.coverages if current_plan is not None else ())
            if odd:
                raise ValueError(
                    f"the new and current plans must price the same coverages to measure a change; {', '.join(sorted(odd))} is in only one"
                )
        has_plan = settings.plan_changes and current_plan is not None and book is not None
        steps = {s.name: s for s in filing_steps(settings, has_plan, self.sources, self.studies, self.reports)}
        for s in self.replace_steps:
            steps[s.name] = s
        self.graph = Graph(list(steps.values()))
        given: dict[str, Any] = {f"settings.{k}": getattr(settings, k) for k in settings.__dataclass_fields__}
        given["settings.year_begins"] = self.year_begins
        given |= {f"choice.{k}": c.value for k, c in chosen.items()}
        given |= {k: t.frame if isinstance(t, Loaded) else t for k, t in tables.items()}
        given["loading exceptions"] = tuple(
            e for t in tables.values() if isinstance(t, Loaded) for e in t.exceptions
        ) + _mismatched(tables, settings, self.sources)
        given["extra checks"] = self.extra_checks
        given["report definitions"] = {k: tables[k].definitions for k in self.reports if isinstance(tables[k], Loaded)}
        if has_plan:
            given |= {
                "current plan": current_plan,
                "new plan": self.starting_plan,
                "book": book,
                "new factors": self.new_factors,
            }
        if self.studies:
            given |= (
                {"new plan": self.starting_plan}
                | {f"study/{s.table}": s for s in self.studies}
                | {f"model/{k}": m for k, m in self.models.items()}
            )
        self._given = given
        self._values: dict[str, Any] = {}
        self._hashes: dict[str, str] = {}
        self.events: list[Event] = []

    # ---- results ----
    def __getitem__(self, step: str) -> Any:
        if step not in self._values:
            if not self._hashes:
                self._hashes = {k: _hash_once(self.cache, v) for k, v in self._given.items()}
            values, self._hashes, log = evaluate(
                self.graph, [step], self._given | self._values, self.cache, self._hashes
            )
            self._values |= {k: v for k, v in values.items() if k not in self._given}
            self.events += log
        return self._values[step]

    def complete(self) -> "FilingRun":
        for s in self.graph.steps:
            self[s]
        return self

    def trend_tests(self, coverage: str) -> tuple[TrendTest, ...]:
        """P-values, intervals and residual checks for every trend the run fitted."""
        t: TrendChoice = self[f"trend/{coverage}"]
        rolling = [k for k in t.frequency if not k.startswith("separate")]
        return trend_tests(t.data, rolling, 4 if self.sources.quarterly else 1) + separate_tests(t.separate, 4 if self.sources.quarterly else 1)

    # ---- where a person is needed ----
    @property
    def concerns(self) -> tuple[Concern, ...]:
        """Where the data does not settle a judgment and it matters, largest first. Data warnings are in ``data checks``.

        A trend is listed when another reading of the data would move the overall change by ``MATERIAL`` or more.
        The rest are in ``small_concerns``: nearly every trend is uncertain, so listing them all points nowhere.
        """
        return tuple(x for x in self._concerns if x.points is None or x.points >= MATERIAL)

    @property
    def small_concerns(self) -> tuple[Concern, ...]:
        """Trends the data does not settle, on coverages too small to move the overall change much."""
        return tuple(x for x in self._concerns if x.points is not None and x.points < MATERIAL)

    @cached_property
    def _concerns(self) -> tuple[Concern, ...]:
        s, w = self.settings, {}
        for c in s.coverages:
            w[c] = float(self[f"premium/{c}"].earned_premium.iloc[-1]) * list(self[f"on-level/{c}"].value.values())[-1]
        out, rest = [], []
        for c in s.coverages:
            t, p, share = self[f"trend/{c}"], self[f"premium trend/{c}"], w[c] / (sum(w.values()) or 1.0)
            # from the middle of the years used to the middle of the year the new rates cover
            n = min(s.years_for(c), len(self[f"premium/{c}"]))
            years = max((pd.Timestamp(s.effective) - pd.Timestamp(s.valuation)).days / 365.25 + n / 2 + (s.in_effect_months + s.term_months) / 24, 1.0)
            moves = lambda a, b: share * abs(((1 + a) / (1 + b)) ** years - 1)
            start = t.annual if t.start is None else t.start
            others = t.others or (None,) * len(t.concerns)
            out += [Concern(f"loss trend/{c}", m, moves(start + UNKNOWN if x is None else x, start)) for m, x in zip(t.concerns, others)]
            if p.concerns and p.label != "none":
                far = p.annual + UNKNOWN / 2 if p.range is None else max(p.range, key=lambda x: abs(x - p.annual))
                out += [Concern(f"premium trend/{c}", m, moves(far, p.annual)) for m in p.concerns]
            if not self._allowed(c):
                rest.append(
                    Concern(
                        f"loss trend/{c}",
                        f"{t.annual:+.1%} for losses with {p.annual:+.1%} for premium is not a trend {CALIFORNIA_WINDOWS.state} allows "
                        f"({CALIFORNIA_WINDOWS.rule}); it needs a variance",
                    )
                )
            rest += [Concern(f"expenses/{c}", x) for x in self[f"expenses/{c}"].concerns]
        return (*rest, *sorted(out, key=lambda x: -(x.points or 0.0)))

    def _allowed(self, c: str) -> bool:
        """Whether the chosen loss and premium trends are a pair the state's rule offers. True where there is no rule."""
        view = self[f"growth/{c}"]
        if view is None or not view.options:
            return True
        a, b = self[f"trend/{c}"].annual, self[f"premium trend/{c}"].annual
        return any(abs(o.loss - a) < 5e-4 and abs(o.premium - b) < 5e-4 for o in view.options)

    def growth_options(self, coverage: str) -> list[dict[str, Any]]:
        """The trends the state allows for a coverage, each with its premium trend and the change it gives, lowest net growth first.

        Where no rule is recorded, the engine's own estimate is the only row. ``growth/<coverage>`` holds the reasons for the recommendation.
        """
        view: GrowthView | None = self[f"growth/{coverage}"]
        if view is None:
            raise ValueError(f"no trend can be fitted for {coverage}")
        rows = [(o.label, f"{o.points} points", o.loss, o.premium, o.net, o.credibility) for o in sorted(view.options, key=lambda o: o.net)]
        rows = rows or [(view.recommended, view.premium, view.estimate_loss, view.estimate_premium, view.estimate_net, None)]
        names, out = {f"loss trend/{coverage}", f"premium trend/{coverage}"}, []
        kept = [c for c in self.choices.values() if c.name not in names]
        now = self[f"trend/{coverage}"].label, self[f"premium trend/{coverage}"].label
        for label, with_it, loss, premium, net, z in rows:
            i = self._with(f"trying {label}", choices=[*kept, *_growth_pair(coverage, label, with_it, "trying")])[f"indication/{coverage}"]
            out.append(
                {"trend": label, "premium trend": with_it, "loss": loss, "premium": premium, "net": net, "credibility": z}
                | {"change": i.credibility_weighted_change if i.permitted is None else i.permitted.maximum}
                | {"recommended": label == view.recommended, "chosen": (label, with_it) == now}
            )
        return out

    def choose_growth(self, coverage: str, label: str, source: str, rationale: str = "") -> "FilingRun":
        """Choose one of the allowed trends for losses, and with it the premium trend over the same points."""
        view: GrowthView | None = self[f"growth/{coverage}"]
        offered = {} if view is None else {o.label: f"{o.points} points" for o in view.options} or {view.recommended: view.premium}
        if label not in offered:
            raise ValueError(f"'{label}' is not an allowed trend for {coverage}; choose from {', '.join(offered)}")
        names = {f"loss trend/{coverage}", f"premium trend/{coverage}"}
        return self._with(
            f"growth/{coverage}: {label} by {source}" + (f" ({rationale})" if rationale else ""),
            choices=[*(c for c in self.choices.values() if c.name not in names), *_growth_pair(coverage, label, offered[label], source, rationale)],
        )

    @property
    def needs_choice(self) -> tuple[str, ...]:
        """Judgments the engine will not make for anyone: a weak trend still on its default, or chosen without a reason."""
        weak = dict.fromkeys(x.item for x in self.concerns if x.item in self.choices)
        return tuple(n for n in weak if not self.choices[n].reviewed or not self.choices[n].rationale.strip())

    def trend_options(self, coverage: str) -> dict[str, tuple[float, float]]:
        """Every loss trend on offer: its annual rate, and the indicated change it would give."""
        name, now = f"loss trend/{coverage}", self[f"trend/{coverage}"]
        out = {}
        for k, annual in now.options.items():
            i = self._with(f"trying {k}", choices=[*(c for c in self.choices.values() if c.name != name), Choice(name, Pick(k))])
            out[k] = (annual, i[f"indication/{coverage}"].indicated_change)
        return out

    @property
    def not_permitted(self) -> tuple[str, ...]:
        """Coverages filed outside the band the California formula allows."""
        return tuple(
            c
            for c in self.settings.coverages
            if (p := self[f"indication/{c}"].permitted) is not None and not p.allows(float(self[f"filed/{c}"].value))
        )

    @property
    def unreviewed(self) -> tuple[str, ...]:
        """Judgments nobody has looked at yet."""
        return tuple(c.name for c in self.choices.values() if not c.reviewed)

    @cached_property
    def id(self) -> str:
        """Same data, settings, choices, approvals and engine: same id."""
        self.complete()
        return content_hash(
            [
                engine_version(),
                {k: self._hashes[k] for k in sorted(self._given)},
                {k: (c.source, c.rationale) for k, c in sorted(self.choices.items())},
                *([self.approvals] if self.approvals else []),
            ]
        )[:16]

    def output_hashes(self) -> dict[str, str]:
        self.complete()
        return {s: self._hashes[s] for s in self.graph.steps}

    # ---- approval ----
    def review(self) -> tuple[sign_off.Review, ...]:
        """Every judgment with who approved it, and whether that still stands."""
        return sign_off.review(self)

    @property
    def not_approved(self) -> tuple[str, ...]:
        return tuple(r.item for r in self.review() if not r.approved)

    def approve(self, items: str | Sequence[str], by: str, note: str = "") -> "FilingRun":
        """``by`` has looked at these judgments as they stand now, and the evidence behind them."""
        names = [items] if isinstance(items, str) else list(items)
        unsettled = set(self.needs_choice)
        waiting = [n for n in names if n in unsettled]
        if waiting:
            why = next(x.message for x in self.concerns if x.item == waiting[0])
            raise ValueError(
                f"{', '.join(waiting)}: the data is too weak to approve the engine's own trend ({why}). "
                "Choose one with a reason first; trend_options shows what each would do"
            )
        return self._with(
            f"approved by {by}: {', '.join(names)}" + (f" ({note})" if note else ""),
            approvals=sign_off.approve(self, names, by, self._clock(), note),
        )

    def withdraw_approval(self, items: str | Sequence[str], by: str, reason: str = "") -> "FilingRun":
        names = {items} if isinstance(items, str) else set(items)
        return self._with(
            f"approval withdrawn by {by}: {', '.join(sorted(names))}" + (f" ({reason})" if reason else ""),
            approvals=tuple(a for a in self.approvals if a.item not in names),
        )

    # ---- changes ----
    def _with(self, note: str, **changes: Any) -> "FilingRun":
        now = (
            dict(
                settings=self.settings,
                tables=self.tables,
                choices=list(self.choices.values()),
                current_plan=self.current_plan,
                book=self.book,
                new_plan=self.new_plan,
                new_factors=self.new_factors,
                studies=self.studies,
                models=self.models,
                approvals=self.approvals,
                extra_checks=self.extra_checks,
                replace_steps=self.replace_steps,
            )
            | changes
        )
        return FilingRun(**now, cache=self.cache, clock=self._clock, log=(*self.log, LogEntry(self._clock(), note)))

    def choose(self, name: str, value: Any, source: str, rationale: str = "") -> "FilingRun":
        if name not in self.choices:
            raise KeyError(f"there is no choice named '{name}'")
        old = self.choices[name]
        note = f"{name}: {_show(old.value)} to {_show(value)} by {source}" + (f" ({rationale})" if rationale else "")
        return self._with(
            note,
            choices=[*(c for c in self.choices.values() if c.name != name), Choice(name, value, source, rationale)],
        )

    def with_settings(self, **changes: Any) -> "FilingRun":
        s = replace(self.settings, **changes)
        after = Sources.of(self.tables, s.method)
        keep = {c.name for c in standard_choices(s, sources=after)} | {
            f"factors/{x.table}" for x in self.studies
        }
        was = {
            c.name: c for c in standard_choices(self.settings, sources=self.sources)
        }  # a default nobody touched follows the new settings
        return self._with(
            "settings: " + ", ".join(f"{k} to {_show(v)}" for k, v in changes.items()),
            settings=s,
            choices=[c for c in self.choices.values() if c.name in keep and c != was.get(c.name)],
        )

    def with_tables(self, **tables: Any) -> "FilingRun":
        now = self.tables | tables
        same = Sources.of(now, self.settings.method) == self.sources  # another kind of data starts from its own defaults
        return self._with(
            "new data: " + ", ".join(tables),
            tables=now,
            choices=[c for c in self.choices.values() if same or c.reviewed],
        )

    def without_repeated_claims(self, by: str, reason: str = "") -> "FilingRun":
        """Take out exact copies of claims and of their payments. Claims that share a number but differ are left, and still stop the run."""
        c, t = self.tables["claims"], self.tables["claim_transactions"]
        frame = lambda x: x.frame if isinstance(x, Loaded) else x
        fixed = drop_repeated_claims(frame(c), frame(t))
        if not fixed.removed:
            raise ValueError("no claim is listed twice with the same facts" + (f"; {len(fixed.left)} numbers repeat: {fixed.why}" if fixed.left else ""))
        put = lambda x, f: replace(x, frame=f) if isinstance(x, Loaded) else f
        return self._with(
            f"{fixed.message}, by {by}" + (f" ({reason})" if reason else ""),
            tables=self.tables | {"claims": put(c, fixed.claims), "claim_transactions": put(t, fixed.transactions)},
        )

    def with_new_factors(self, factors: Sequence[Any]) -> "FilingRun":
        return self._with("new factors: " + ", ".join(t.name for t in factors), new_factors=tuple(factors))

    def with_studies(
        self, studies: Sequence[FactorStudy], models: Mapping[str, RatingModel] | None = None
    ) -> "FilingRun":
        """Other evidence for the factors. Selections stay for the tables still studied."""
        keep = {f"factors/{s.table}" for s in studies}
        return self._with(
            "factor studies: " + ", ".join(s.table for s in studies),
            studies=tuple(studies),
            models=self.models if models is None else models,
            choices=[
                c for c in self.choices.values() if not c.name.startswith("factors/") or (c.name in keep and c.reviewed)
            ],
        )

    def set_factor(self, table: str, row: Any, value: float, source: str, reason: str = "") -> "FilingRun":
        """One factor set by hand; the others stay as they were selected."""
        name, cells = f"factors/{table}", row if isinstance(row, tuple) else (row,)
        if name not in self.choices:
            raise KeyError(f"table '{table}' is not being studied")
        now = self.choices[name]
        old = now.value if isinstance(now.value, Selected) else Selected(now.value)
        before = self[name].values
        if cells not in before:
            raise KeyError(f"table '{table}' has no row {cells}")
        new = Selected(old.start, (*(h for h in old.by_hand if h[0] != cells), (cells, float(value), reason)))
        note = f"{table}, {' / '.join(map(str, cells))}: {before[cells]} to {value} by {source}" + (
            f" ({reason})" if reason else ""
        )
        return self._with(
            note,
            choices=[*(c for c in self.choices.values() if c.name != name), Choice(name, new, source, now.rationale)],
        )

    def with_new_plan(self, plan: Plan | None) -> "FilingRun":
        """File another structure: variables added, dropped or rated differently. Base rates still solve to the filed change."""
        return self._with("new plan: " + ("the current one" if plan is None else plan.name), new_plan=plan)

    @property
    def starting_plan(self) -> Plan | None:
        """What the proposed plan starts from: the new structure when there is one."""
        return self.new_plan if self.new_plan is not None else self.current_plan

    @property
    def changed_tables(self) -> tuple[Any, ...]:
        """Every factor table set on the starting plan, however it was chosen."""
        return (*self.new_factors, *(self[f"factors/{s.table}"].table for s in self.studies))


def _growth_pair(coverage: str, loss: str, premium: str, source: str, rationale: str = "") -> tuple[Choice, Choice]:
    return Choice(f"loss trend/{coverage}", Pick(loss), source, rationale), Choice(f"premium trend/{coverage}", Pick(premium), source, rationale)


def _check_studies(
    studies: Sequence[FactorStudy], models: Mapping[str, RatingModel], plan: Plan | None, given: Sequence[Any]
) -> None:
    names = [s.table for s in studies]
    if studies and plan is None:
        raise ValueError("factors are studied against the current rating plan, which is not given")
    for s in studies:
        if names.count(s.table) > 1:
            raise ValueError(f"table '{s.table}' is studied twice")
        if s.table in {t.name for t in given}:
            raise ValueError(f"table '{s.table}' is both studied and given in new_factors")
        if s.table in plan.base_tables:  # type: ignore[union-attr]
            raise ValueError(f"'{s.table}' holds base rates, which follow from the filed change")
        plan.table(s.table)  # type: ignore[union-attr]
        for m in s.models:
            if m not in models:
                raise KeyError(f"table '{s.table}' uses model '{m}', which is not given")


def _mismatched(tables: Mapping[str, Any], s: Settings, sources: Sources) -> tuple[DataException, ...]:
    """Premium and losses have to be measured the same way, as their files say they are."""
    out = []
    used = {k: tables[k].definitions for k in sources.tables if isinstance(tables[k], Loaded)}
    p, l = (
        next((used[k] for k in names if k in used), None)
        for names in (("policy_transactions", "premium_summary"), ("claim_transactions", "loss_summary"))
    )
    if p is not None and l is not None and p.premium != l.losses:
        out.append(
            DataException(
                "premium and losses on one basis",
                "error",
                "loss_summary" if sources.losses == "totals" else "claim_transactions",
                f"premium is {p.premium} but losses are {l.losses}",
            )
        )
    unused = [c for c in sources.industry if c not in s.coverages]
    if unused:
        out.append(
            DataException(
                "industry coverages are used",
                "warning",
                "industry_losses",
                f"industry losses are given for {', '.join(unused)}, which is not a coverage of this run",
            )
        )
    if sources.losses == "totals" and l is not None and l.large_loss_cap is not None and l.large_loss_cap != s.loss_cap:
        out.append(
            DataException(
                "large loss cap agrees",
                "error",
                "loss_summary",
                f"the carrier capped losses at {l.large_loss_cap:,.0f}, but the run "
                + ("has no cap" if s.loss_cap is None else f"caps at {s.loss_cap:,.0f}"),
            )
        )
    return tuple(out)


def _show(v: Any) -> str:
    return v.label if isinstance(v, Pick) else str(v)


def _hash_once(cache: Cache, value: Any) -> str:
    """Large inputs are hashed once per cache, by identity (inputs are never edited in place)."""
    if not isinstance(value, (pd.DataFrame, Book)):
        return content_hash(value)
    known = cache.__dict__.setdefault("_inputs", {})
    if id(value) not in known:
        known[id(value)] = (value, content_hash(value))  # the reference keeps the id from being reused
    return known[id(value)][1]
