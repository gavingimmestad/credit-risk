"""A loan book: single names and pools of small loans, read from CSV."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass

from .irb import CLASSES, PD_FLOOR, capital, correlation

COLUMNS = ("id", "name", "sector", "class", "ead", "pd", "lgd", "maturity", "rate", "pool")


@dataclass(frozen=True)
class Loan:
    """One borrower, or with ``pool`` a pool of many small, alike loans.

    ``ead`` is exposure at default, ``pd`` the one-year probability of default, ``lgd``
    the share lost if it defaults, ``maturity`` years left and ``rate`` its interest rate.
    """

    id: str
    name: str
    sector: str
    asset_class: str
    ead: float
    pd: float
    lgd: float
    maturity: float
    rate: float
    pool: bool = False

    def __post_init__(self) -> None:
        if self.asset_class not in CLASSES:
            raise ValueError(f"{self.id}: class must be one of {', '.join(CLASSES)}")
        if not (math.isfinite(self.ead) and self.ead > 0):
            raise ValueError(f"{self.id}: ead must be positive")
        if not 0 < self.pd < 1:
            raise ValueError(f"{self.id}: pd must be between 0 and 1, such as 0.01 for 1%")
        if not 0 <= self.lgd <= 1:
            raise ValueError(f"{self.id}: lgd must be between 0 and 1")
        if not (math.isfinite(self.maturity) and 0 < self.maturity <= 40):
            raise ValueError(f"{self.id}: maturity must be in years, above 0 and at most 40")
        if not (math.isfinite(self.rate) and 0 <= self.rate < 1):
            raise ValueError(f"{self.id}: rate must be a decimal, such as 0.07 for 7%")

    @property
    def floored_pd(self) -> float:
        return max(self.pd, PD_FLOOR[self.asset_class])

    @property
    def correlation(self) -> float:
        return correlation(self.asset_class, self.floored_pd)

    @property
    def expected_loss(self) -> float:
        return self.floored_pd * self.lgd * self.ead

    @property
    def irb_capital(self) -> float:
        return capital(self.asset_class, self.pd, self.lgd, self.maturity) * self.ead


# How spreadsheets put yes and no.
YES_NO = {"yes": True, "y": True, "true": True, "1": True,
          "no": False, "n": False, "false": False, "0": False, "": False}


def read_csv(path: str) -> list[Loan]:
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not UTF-8 text. In Excel, save it as CSV UTF-8") from None
    if not rows:
        raise ValueError(f"{path}: no loans")
    missing = set(COLUMNS) - set(rows[0])
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    loans = []
    for line, row in enumerate(rows, start=2):
        try:
            if None in row.values():
                raise ValueError("too few columns")
            pool = YES_NO.get(row["pool"].strip().lower())
            if pool is None:
                raise ValueError(f"pool is yes or no, not {row['pool']!r}")
            loans.append(Loan(id=row["id"], name=row["name"], sector=row["sector"],
                              asset_class=row["class"], ead=float(row["ead"]),
                              pd=float(row["pd"]), lgd=float(row["lgd"]),
                              maturity=float(row["maturity"]), rate=float(row["rate"]),
                              pool=pool))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}, line {line}: {exc}") from None
    if len({loan.id for loan in loans}) != len(loans):
        raise ValueError(f"{path}: loan ids must be unique")
    return loans
