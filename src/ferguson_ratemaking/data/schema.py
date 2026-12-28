"""The standard tables, and how a carrier's file becomes one of them.

A mapping says which of the carrier's columns is which, how its codes and dates
read, and how amounts are signed. It is data: save it once per carrier and use
it for every later upload. Nothing is dropped or defaulted silently. Every value
that cannot be read becomes an exception naming its rows.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Field:
    name: str
    kind: str = "text"  # text | number | date | flag
    required: bool = True  # the column must be there
    blank: bool = False  # single values may be missing
    allowed: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None
    meaning: str = ""


@dataclass(frozen=True)
class TableSpec:
    name: str
    fields: tuple[Field, ...]
    key: tuple[str, ...]  # what makes a row unique

    def field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"'{self.name}' has no field '{name}'")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)


def _opt(name: str, kind: str = "text", meaning: str = "", **kw: Any) -> Field:
    return Field(name, kind, required=False, blank=True, meaning=meaning, **kw)


POLICY_TRANSACTIONS = TableSpec("policy_transactions", (
    Field("transaction_id"),
    Field("policy_id"),
    Field("coverage"),
    Field("transaction_type", allowed=("new", "renewal", "endorsement", "cancellation", "reinstatement", "audit")),
    Field("booked_date", "date", meaning="accounting date: when it counts as written"),
    Field("effective_date", "date", meaning="first day this transaction's premium covers"),
    Field("expiration_date", "date", meaning="day cover ends; the premium is earned evenly up to it"),
    Field("written_premium", "number", meaning="signed: a cancellation or reduction is negative"),
    Field("written_exposure", "number", meaning="signed, in earned-exposure units for this transaction's own period"),
    _opt("term_effective_date", "date", "start of the policy term, for policy year data"),
    _opt("risk_id"), _opt("state"), _opt("line"), _opt("program"), _opt("territory"),
), ("transaction_id", "coverage"))

CLAIMS = TableSpec("claims", (
    Field("claim_id"),
    Field("policy_id"),
    Field("coverage"),
    Field("loss_date", "date"),
    Field("report_date", "date"),
    Field("close_date", "date", blank=True, required=False, meaning="blank while open"),
    _opt("occurrence_id", meaning="claims from one event; caps apply to the occurrence when given"),
    _opt("cat_code", meaning="blank when not a catastrophe"),
    _opt("policy_effective_date", "date"), _opt("status", allowed=("open", "closed")),
    _opt("risk_id"), _opt("state"), _opt("line"), _opt("program"), _opt("territory"),
), ("claim_id",))

CLAIM_TRANSACTIONS = TableSpec("claim_transactions", (
    Field("claim_id"),
    Field("transaction_date", "date"),
    Field("paid_loss", "number", meaning="this payment, not the running total; before recoveries"),
    Field("paid_alae", "number", meaning="this payment"),
    Field("case_loss", "number", meaning="case reserve after this transaction"),
    Field("case_alae", "number", meaning="case reserve after this transaction"),
    _opt("recovered", "number", "salvage and subrogation received, positive"),
), ())

EXPENSES = TableSpec("expenses", (
    Field("calendar_year", "number"),
    Field("category"),
    Field("amount", "number"),
    _opt("coverage"), _opt("state"),
), ("calendar_year", "category", "coverage", "state"))

RATE_CHANGES = TableSpec("rate_changes", (
    Field("effective_date", "date"),
    Field("change", "number", low=-0.9, high=3.0, meaning="+0.05 for a 5% increase"),
    _opt("coverage"), _opt("renewal_date", "date"), _opt("filing_id"),
), ("effective_date", "coverage"))

LOSS_SUMMARY = TableSpec("loss_summary", (
    Field("origin_start", "date", meaning="first day of the accident (or policy, or report) period"),
    Field("evaluation_date", "date"),
    Field("paid_loss", "number"), Field("paid_alae", "number"), Field("case_loss", "number"), Field("case_alae", "number"),
    _opt("reported", "number", low=0), _opt("closed", "number", low=0), _opt("closed_with_pay", "number", low=0),
    _opt("paid_excess", "number", "taken out of paid_loss by a large loss cap", low=0),
    _opt("incurred_excess", "number", "taken out of paid plus case by a large loss cap", low=0),
    _opt("coverage"), _opt("cat", "flag"),
), ("origin_start", "evaluation_date", "coverage", "cat"))

PREMIUM_SUMMARY = TableSpec("premium_summary", (
    Field("period_start", "date"),
    Field("earned_premium", "number"), Field("earned_exposure", "number", low=0),
    _opt("written_premium", "number"), _opt("written_exposure", "number"), _opt("coverage"),
    _opt("on_level_premium", "number", "earned premium the carrier has already restated to current rates"),
), ("period_start", "coverage"))

QUARTERLY_LOSSES = TableSpec("quarterly_losses", (
    Field("period_start", "date", meaning="first day of the calendar quarter"),
    Field("claims", "number", low=0, meaning="claims closed with payment in the quarter, without catastrophes"),
    Field("loss", "number", meaning="loss and ALAE paid in the quarter, without catastrophes"),
    _opt("reported", "number", "claims reported in the quarter, without catastrophes", low=0),
    _opt("closed_loss", "number", "everything ever paid on the claims closed in the quarter, without catastrophes"),
    _opt("earned_exposure", "number", "for the quarter; needed when the premium table is yearly", low=0),
    _opt("earned_premium", "number"), _opt("coverage"),
), ("period_start", "coverage"))

FEES = TableSpec("fees", (
    Field("period_start", "date", meaning="first day of the month, quarter or year"),
    Field("amount", "number", low=0, meaning="fees and flat charges that count as premium but are not in the premium tables"),
    _opt("coverage", meaning="blank for a fee on the whole policy, which is shared by earned premium"),
), ("period_start", "coverage"))

INDUSTRY_LOSSES = TableSpec("industry_losses", (
    Field("period_start", "date", meaning="first day of the calendar quarter"),
    Field("earned_exposure", "number", low=0),
    Field("claims", "number", low=0, meaning="the industry's paid claims in the quarter, such as ISO Fast Track for the state"),
    Field("loss", "number", meaning="the industry's paid losses in the quarter"),
    _opt("coverage", meaning="the run's own coverage name; repeat a series for each coverage it stands for"),
), ("period_start", "coverage"))

CHARGED_PREMIUM = TableSpec("charged_premium", (
    Field("policy_id"),
    Field("coverage"),
    Field("premium", "number", low=0, meaning="what the policy in force is charged for a full term, before fees"),
    _opt("risk_id", meaning="the vehicle or other item, as the rated book names it"),
    _opt("rated_on", "date", "the day whose rates were used: usually the start of the current term"),
    _opt("current_rates", "flag", "whether the premium is on the current rates; overrides rated_on"),
), ("policy_id", "risk_id", "coverage"))

LOSS_REPORT = TableSpec("loss_report", (
    Field("origin_start", "date", meaning="first day of the accident year or quarter"),
    Field("evaluation_date", "date"),
    _opt("paid_loss", "number"), _opt("paid_alae", "number"),
    _opt("incurred_loss", "number", "paid plus case reserves"), _opt("incurred_alae", "number"),
    _opt("reported", "number", "claims reported to date"),
    _opt("coverage"), _opt("cat", "flag"),
), ("origin_start", "evaluation_date", "coverage", "cat"))

PREMIUM_REPORT = TableSpec("premium_report", (
    Field("period_start", "date", meaning="first day of the calendar year or quarter"),
    _opt("written_premium", "number"), _opt("earned_premium", "number"), _opt("written_exposure", "number"), _opt("earned_exposure", "number"),
    _opt("coverage"),
), ("period_start", "coverage"))

TABLES = {t.name: t for t in (POLICY_TRANSACTIONS, CLAIMS, CLAIM_TRANSACTIONS, EXPENSES, RATE_CHANGES, LOSS_SUMMARY, PREMIUM_SUMMARY, QUARTERLY_LOSSES, INDUSTRY_LOSSES, FEES, CHARGED_PREMIUM, LOSS_REPORT, PREMIUM_REPORT)}


@dataclass(frozen=True)
class Definitions:
    """What the numbers mean. Two sources are only compared when these agree."""

    losses: str = "direct"  # direct | net of reinsurance
    premium: str = "direct"
    alae: str = "separate"  # separate | in loss | not included
    recoveries: str = "separate"  # salvage and subrogation: separate | already netted | not known
    large_loss_cap: float | None = None  # already applied by the carrier
    evaluated: str = ""  # valuation date, ISO
    note: str = ""

    def differences(self, other: "Definitions") -> tuple[str, ...]:
        a, b = asdict(self), asdict(other)
        return tuple(f"{k}: {a[k] or 'not stated'} against {b[k] or 'not stated'}" for k in a if k != "note" and a[k] != b[k])


@dataclass(frozen=True)
class ColumnMapping:
    """How one carrier file reads. Saved as JSON with ``dumps``."""

    table: str
    columns: Mapping[str, str]  # standard name -> their heading
    codes: Mapping[str, Mapping[str, str]] = field(default_factory=dict)  # standard name -> their code -> ours
    constants: Mapping[str, str] = field(default_factory=dict)  # standard name -> one value for every row
    date_format: str | None = None  # such as %Y%m%d; None means ISO dates
    flip_sign: tuple[str, ...] = ()  # amounts the carrier shows with the opposite sign
    scale: Mapping[str, float] = field(default_factory=dict)  # 1000 for a file in thousands
    case_is: str = "balance"  # case reserves: balance after each transaction, or change
    keep: tuple[str, ...] = ()  # extra carrier columns to carry along as text (rating variables)
    definitions: Definitions = Definitions()

    def dumps(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    @classmethod
    def loads(cls, text: str) -> "ColumnMapping":
        d = json.loads(text)
        return cls(**{**d, "flip_sign": tuple(d["flip_sign"]), "keep": tuple(d["keep"]),
                      "definitions": Definitions(**d["definitions"])})


@dataclass(frozen=True)
class DataException:
    """One finding a person has to look at."""

    check: str
    severity: str  # error: do not use until fixed | warning: explain | note
    table: str
    message: str
    count: int = 1
    examples: tuple[str, ...] = ()  # keys of the first few rows
    amount: float | None = None  # what is at stake, when it is money
    rows: tuple[int, ...] = field(default=(), repr=False)  # row labels in the loaded table


@dataclass(frozen=True)
class Loaded:
    table: str
    frame: pd.DataFrame
    exceptions: tuple[DataException, ...]
    source: str  # sha256 of the file's content as given, plus the mapping
    dropped_columns: tuple[str, ...]
    definitions: Definitions

    @property
    def ok(self) -> bool:
        return not any(e.severity == "error" for e in self.exceptions)


def load(raw: pd.DataFrame, mapping: ColumnMapping) -> Loaded:
    """The carrier's rows in the standard table, with everything that would not read listed.

    A row with an unreadable value stays in the table (blank), so totals can still
    be compared with the carrier's; the exception says which rows they are.
    """
    if mapping.table not in TABLES:
        raise KeyError(f"unknown table '{mapping.table}'; choose from {', '.join(TABLES)}")
    spec = TABLES[mapping.table]
    unknown = [c for c in (*mapping.columns, *mapping.constants, *mapping.codes, *mapping.scale, *mapping.flip_sign)
               if c not in spec.names and c not in mapping.keep]
    if unknown:
        raise KeyError(f"'{spec.name}' has no field {', '.join(sorted(set(unknown)))}")
    out, bad = {}, []
    raw = raw.reset_index(drop=True)
    for f in spec.fields:
        if f.name in mapping.constants:
            s = pd.Series(mapping.constants[f.name], index=raw.index, dtype=object)
        elif f.name in mapping.columns:
            theirs = mapping.columns[f.name]
            if theirs not in raw.columns:
                bad.append(DataException("missing column", "error", spec.name, f"the file has no column '{theirs}' (for {f.name})", len(raw)))
                continue
            s = raw[theirs]
        else:
            if f.required:
                bad.append(DataException("missing column", "error", spec.name, f"nothing is mapped to {f.name}", len(raw)))
            continue
        out[f.name] = _convert(s, f, mapping, spec.name, bad)
    frame = pd.DataFrame(out, index=raw.index)
    for k in mapping.keep:
        if k not in raw.columns:
            bad.append(DataException("missing column", "error", spec.name, f"the file has no column '{k}'", len(raw)))
        else:
            s = _text(raw[k])
            frame[k] = s.map(lambda v, m=mapping.codes.get(k, {}): m.get(v, v), na_action="ignore")
    if mapping.case_is == "change" and spec is CLAIM_TRANSACTIONS and {"case_loss", "case_alae", "claim_id", "transaction_date"} <= set(frame):
        order = frame.sort_values(["claim_id", "transaction_date"], kind="stable")
        frame[["case_loss", "case_alae"]] = order.groupby("claim_id")[["case_loss", "case_alae"]].cumsum().round(2)
    elif mapping.case_is not in ("balance", "change"):
        raise ValueError("case_is must be 'balance' or 'change'")
    used = {*mapping.columns.values(), *mapping.keep}
    return Loaded(spec.name, frame, tuple(bad), fingerprint(raw, mapping), tuple(c for c in map(str, raw.columns) if c not in used),
                  mapping.definitions)


def fingerprint(raw: pd.DataFrame, mapping: ColumnMapping | None = None) -> str:
    """Same content and same mapping, same fingerprint."""
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in raw.columns]).encode())
    for c in raw.columns:
        s = raw[c]
        h.update(pd.util.hash_pandas_object(s if s.dtype != object else s.map(repr), index=False).to_numpy().tobytes())
    if mapping is not None:
        h.update(mapping.dumps().encode())
    return h.hexdigest()


def _text(s: pd.Series) -> pd.Series:
    """Text with blanks as missing, and whole numbers without a trailing .0."""
    if pd.api.types.is_float_dtype(s):
        whole = s.dropna()
        if len(whole) and (whole == whole.round()).all():
            s = s.astype("Int64")
    t = s.astype("string").str.strip()
    return t.mask(t == "").astype(object).where(lambda x: x.notna(), None)


def _convert(s: pd.Series, f: Field, m: ColumnMapping, table: str, bad: list[DataException]) -> pd.Series:
    def report(mask: pd.Series, check: str, message: str, severity: str = "error") -> None:
        if mask.any():
            at = mask[mask].index
            seen = list(dict.fromkeys(str(v) for v in s[mask].head(200)))[:5]
            bad.append(DataException(check, severity, table, f"{f.name}: {message}", int(mask.sum()), tuple(seen), rows=tuple(at[:1000])))

    text = _text(s) if f.kind != "number" or not pd.api.types.is_numeric_dtype(s) else None
    if f.name in m.codes:
        codes = m.codes[f.name]
        text = _text(s) if text is None else text
        known = text.isin(set(codes) | (set(codes.values()) if not f.allowed else set())) | text.isna()
        report(~known, "unmapped code", "codes that are not in the mapping")
        text = text.map(lambda v: codes.get(v, v), na_action="ignore").where(known, None)
    if f.kind == "text":
        out = text
        if f.allowed and f.name not in m.codes:
            report(out.notna() & ~out.isin(f.allowed), "unexpected value", f"should be one of {', '.join(f.allowed)}")
            out = out.where(out.isin(f.allowed), None)
    elif f.kind == "date":
        out = s if pd.api.types.is_datetime64_any_dtype(s) else pd.to_datetime(text, format=m.date_format or "ISO8601", errors="coerce")
        out = pd.Series(out, index=s.index).dt.normalize()
        report(out.isna() & text.notna(), "unreadable date", "values that are not dates" + (f" in the form {m.date_format}" if m.date_format else ""))
    elif f.kind == "flag":
        yes, no = {"y", "yes", "true", "1", "t"}, {"n", "no", "false", "0", "f"}
        low = text.str.lower()
        out = low.map(lambda v: True if v in yes else False if v in no else None, na_action="ignore")
        report(low.notna() & out.isna(), "unreadable flag", "values that are not yes or no")
    else:
        if text is None:
            out = s.astype(float)
        else:
            t = text.str.replace(r"[$,\s]", "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            pct = t.str.endswith("%").fillna(False).astype(bool)
            out = pd.to_numeric(t.str.rstrip("%"), errors="coerce").astype(float)
            out = out.where(~pct, out / 100)
            report(out.isna() & text.notna(), "unreadable number", "values that are not numbers")
        report(np.isinf(out), "unreadable number", "infinite values")
        out = out * m.scale.get(f.name, 1.0) * (-1.0 if f.name in m.flip_sign else 1.0)
        if f.low is not None or f.high is not None:
            lo, hi = -np.inf if f.low is None else f.low, np.inf if f.high is None else f.high
            report(out.notna() & ~out.between(lo, hi), "out of range", f"should be between {lo:g} and {hi:g}")
    if not f.blank:
        report(out.isna() & (s.isna() if text is None else text.isna()), "blank", "blank values")
    return out


def melt_coverages(raw: pd.DataFrame, coverages: Sequence[str], columns: Mapping[str, str]) -> pd.DataFrame:
    """One row per coverage from a file with a column per coverage.

    ``columns`` maps a new column to a pattern: ``{"written_premium": "WRTN_PREM_{coverage}"}``.
    Rows where every listed amount is zero or blank are left out.
    """
    parts = []
    used = {p.format(coverage=c) for p in columns.values() for c in coverages}
    gone = sorted(used - set(raw.columns))
    if gone:
        raise KeyError(f"the file has no column {', '.join(gone)}")
    rest = [c for c in raw.columns if c not in used]
    for c in coverages:
        part = raw[rest].copy()
        for new, pattern in columns.items():
            part[new] = raw[pattern.format(coverage=c)]
        part["coverage"] = c
        some = np.zeros(len(part), bool)
        for new in columns:
            v = pd.to_numeric(part[new], errors="coerce")
            some |= (v.fillna(0) != 0).to_numpy() | (v.isna() & part[new].notna()).to_numpy()
        parts.append(part[some])
    return pd.concat(parts, ignore_index=True)
