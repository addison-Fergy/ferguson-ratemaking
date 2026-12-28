"""Corrections safe enough to make from the file alone, each returned with what it removed.

Only an exact copy is ever removed. Two rows that share a number and differ are
a question for the carrier, and stay.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RepeatedClaims:
    claims: pd.DataFrame
    transactions: pd.DataFrame
    removed: tuple[str, ...]  # claim numbers whose copies were taken out
    paid_removed: float  # loss and ALAE on the transactions that went with them
    left: tuple[str, ...]  # numbers that still appear twice, because their rows differ
    why: str = ""  # what the ones left look like

    @property
    def message(self) -> str:
        n = len(self.removed)
        text = f"{n:,} claim{'s' if n != 1 else ''} listed more than once {'were' if n != 1 else 'was'} reduced to one row"
        text += f", taking out {self.paid_removed:,.0f} of payments listed twice" if self.paid_removed else ", with no payments listed twice"
        return text + (f"; {len(self.left):,} numbers still repeat: {self.why}" if self.left else "")


def drop_repeated_claims(claims: pd.DataFrame, transactions: pd.DataFrame) -> RepeatedClaims:
    """Take out exact copies of claim rows, and of their transactions where those were copied too.

    A claim's transactions count as copied when every one of them appears as
    many times as the claim did, so two equal payments on one day are kept.
    """
    copies = claims.duplicated()
    times = claims.groupby("claim_id").size()
    listed = lambda ids: ids.map(times).astype(float)  # an empty map would keep the type of the ids
    whole = claims[~copies]
    again = whole.claim_id[whole.claim_id.duplicated(keep=False)]
    left = tuple(dict.fromkeys(map(str, again)))
    removed = [c for c in dict.fromkeys(claims.claim_id[copies]) if c not in set(again)]
    columns = list(transactions.columns)
    t = transactions[transactions.claim_id.isin(removed)]
    seen = t.groupby(columns, dropna=False, sort=False).size().reset_index(name="n")
    fits = (seen.n % listed(seen.claim_id) == 0).groupby(seen.claim_id).all()
    copied = t[t.claim_id.isin(fits.index[fits])]
    place = copied.groupby(columns, dropna=False, sort=False).cumcount()
    size = copied.groupby(columns, dropna=False, sort=False)["claim_id"].transform("size")
    extra = copied.index[place >= size / listed(copied.claim_id)]
    gone = transactions.loc[extra]
    # a claim whose rows differ keeps all of them, so its number is put right in one go
    keep = ~copies | claims.claim_id.isin(set(again))
    why = ""
    if left:
        rows = whole[whole.claim_id.isin(set(again))]
        by_coverage = "coverage" in rows and (rows.groupby("claim_id").coverage.nunique() == rows.groupby("claim_id").size()).all()
        why = ("each repeat is another coverage, so number the claims by claim and coverage in both files" if by_coverage
               else "their rows differ, so the carrier has to say which is right")
    return RepeatedClaims(claims[keep].reset_index(drop=True), transactions.drop(index=extra).reset_index(drop=True), tuple(map(str, removed)),
                          float((gone.paid_loss + gone.paid_alae).sum()), left, why)
