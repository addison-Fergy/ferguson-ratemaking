"""The synthetic carrier in the engine's standard tables (ferguson_ratemaking.data)."""
from __future__ import annotations

from typing import Sequence

import pandas as pd

from ..data.schema import ColumnMapping, Loaded, load, melt_coverages
from .lifecycle import _exposure_sign


def policy_transactions(transactions: pd.DataFrame, coverages: Sequence[str], keep: Sequence[str] = ()) -> Loaded:
    """``keep`` carries rating columns along, for a class plan."""
    raw = transactions.copy()
    days = (pd.to_datetime(raw.exp_date) - pd.to_datetime(raw.eff_date)).dt.days
    car_years = days / 365.0 * _exposure_sign(raw)
    for c in coverages:
        raw[f"car_years_{c}"] = car_years * raw[f"has_{c}"].astype(bool)
    long = melt_coverages(raw, coverages, {"written_premium": "written_{coverage}", "written_exposure": "car_years_{coverage}"})
    return load(long, ColumnMapping("policy_transactions", dict(
        transaction_id="txn_id", policy_id="policy_id", risk_id="vehicle_id", coverage="coverage", transaction_type="txn_type",
        booked_date="txn_date", effective_date="eff_date", expiration_date="exp_date", term_effective_date="term_start",
        written_premium="written_premium", written_exposure="written_exposure", territory="frequency_band"), keep=tuple(keep)))


def claims(register: pd.DataFrame) -> Loaded:
    return load(register, ColumnMapping("claims", dict(
        claim_id="claim_id", policy_id="policy_id", risk_id="vehicle_id", coverage="coverage", loss_date="accident_date",
        report_date="report_date", close_date="close_date", cat_code="cat_event")))


def claim_transactions(events: pd.DataFrame) -> Loaded:
    return load(events, ColumnMapping("claim_transactions", dict(
        claim_id="claim_id", transaction_date="event_date", paid_loss="paid_loss", paid_alae="paid_dcc",
        case_loss="case_loss", case_alae="case_dcc")))
