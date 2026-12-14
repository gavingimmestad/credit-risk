"""Portfolio credit loss by Monte Carlo: a multi-factor Gaussian copula.

Each sector has a factor, and the sector factors share one global factor with weight
``sector_corr``. A borrower defaults when sqrt(R) Z_sector + sqrt(1 - R) e falls below
Φ⁻¹(PD), with R its Basel asset correlation, so with one sector and very many small loans
this is exactly the model behind the IRB formula. Single names default or not; a pool
loses its conditional expected loss given its sector factor, as a pool of very many
small loans would.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .book import Loan
from .stats import cdf, ppf

CELLS = 4_000_000   # scenario x loan cells per chunk: about 32 MB of floats


@dataclass
class Result:
    losses: np.ndarray          # total loss in each scenario
    confidence: float
    var: float                  # value at risk: the loss quantile
    es: float                   # expected shortfall: the mean loss at or beyond VaR
    contributions: np.ndarray   # each loan's share of ES, summing to it

    @property
    def expected_loss(self) -> float:
        return float(self.losses.mean())

    @property
    def economic_capital(self) -> float:
        return self.var - self.expected_loss


def simulate(loans: list[Loan], sector_corr: float = 0.5, scenarios: int = 200_000,
             confidence: float = 0.999, seed: int = 7) -> Result:
    if not 0 <= sector_corr <= 1:
        raise ValueError("sector correlation must be between 0 and 1")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    if scenarios * (1 - confidence) < 10:
        raise ValueError("too few scenarios to see that far into the tail")
    sectors = sorted({loan.sector for loan in loans})
    where = np.array([sectors.index(loan.sector) for loan in loans])
    load = np.sqrt([loan.correlation for loan in loans])
    rest = np.sqrt(1 - load ** 2)
    threshold = np.array([ppf(loan.floored_pd) for loan in loans])
    exposure = np.array([loan.lgd * loan.ead for loan in loans])
    pool = np.array([loan.pool for loan in loans])
    single = ~pool
    chunk = max(1000, CELLS // max(1, len(loans)))
    seeds = np.random.SeedSequence(seed).spawn(math.ceil(scenarios / chunk))

    def losses(k: int) -> np.ndarray:
        """Scenario by loan losses for chunk k; the same every time it is asked for."""
        rng = np.random.default_rng(seeds[k])
        n = min(chunk, scenarios - k * chunk)
        common = rng.standard_normal((n, 1))
        factors = (math.sqrt(sector_corr) * common
                   + math.sqrt(1 - sector_corr) * rng.standard_normal((n, len(sectors))))
        z = factors[:, where]
        out = np.zeros((n, len(loans)))
        if single.any():
            assets = load[single] * z[:, single] + rest[single] * rng.standard_normal((n, single.sum()))
            out[:, single] = (assets < threshold[single]) * exposure[single]
        if pool.any():
            rate = cdf((threshold[pool] - load[pool] * z[:, pool]) / rest[pool])
            out[:, pool] = rate * exposure[pool]
        return out

    total = np.concatenate([losses(k).sum(axis=1) for k in range(len(seeds))])
    var = float(np.quantile(total, confidence))
    tail = total >= var
    sums = np.zeros(len(loans))
    start = 0
    for k in range(len(seeds)):           # second pass: who loses money in the tail
        block = losses(k)
        sums += block[tail[start:start + len(block)]].sum(axis=0)
        start += len(block)
    contributions = sums / tail.sum()
    return Result(total, confidence, var, float(contributions.sum()), contributions)
