"""Expected credit loss over a loan's life (CECL), and over the next 12 months (IFRS 9 stage 1)."""

from __future__ import annotations

import math

from .book import Loan

AMORTIZING = ("mortgage", "retail")   # paid down evenly; corporates and cards are bullets here


def ecl(loan: Loan, horizon: float | None = None) -> float:
    """Σ P(survive to year t-1) · P(default in year t) · LGD · balance · discount.

    A constant annual PD, balances paid down in a straight line for amortizing classes,
    and losses discounted mid-year at the loan's own rate. ``horizon`` cuts it short:
    1 for the 12-month figure, None for the whole life.
    """
    life = loan.maturity if horizon is None else min(horizon, loan.maturity)
    pd = loan.floored_pd
    total = 0.0
    for year in range(1, math.ceil(life - 1e-12) + 1):
        start = year - 1
        part = min(1.0, life - start)
        default = (1 - pd) ** start * (1 - (1 - pd) ** part)
        balance = loan.ead * (1 - start / loan.maturity) if loan.asset_class in AMORTIZING else loan.ead
        total += default * loan.lgd * balance / (1 + loan.rate) ** (start + part / 2)
    return total
