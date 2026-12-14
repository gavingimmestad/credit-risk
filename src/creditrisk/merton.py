"""Merton's structural model: a firm's probability of default from its stock price."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .stats import cdf


@dataclass
class Merton:
    assets: float          # market value of the firm's assets, V
    asset_vol: float       # their volatility, σ_V
    distance: float        # distance to default, in standard deviations
    pd: float              # N(-distance)


def _call(v, sigma, debt, years, rate):
    d1 = (math.log(v / debt) + (rate + sigma ** 2 / 2) * years) / (sigma * math.sqrt(years))
    d2 = d1 - sigma * math.sqrt(years)
    return v * float(cdf(d1)) - debt * math.exp(-rate * years) * float(cdf(d2)), float(cdf(d1))


def merton(equity: float, equity_vol: float, debt: float, years: float = 1.0,
           rate: float = 0.0, drift: float | None = None) -> Merton:
    """Equity is a call on the firm's assets struck at its debt.

    Solves E = V N(d1) - D e^(-rT) N(d2) and σ_E E = N(d1) σ_V V for V and σ_V, then
    measures how many standard deviations the assets sit above the debt at the horizon.
    ``drift`` is the assets' expected return; by default the risk-free rate, which gives
    the risk-neutral PD.
    """
    if not (equity > 0 and equity_vol > 0 and debt > 0 and years > 0):
        raise ValueError("equity, its volatility, debt and years must all be positive")
    sigma = equity_vol * equity / (equity + debt)
    v = equity + debt
    for _ in range(500):
        lo, hi = equity, equity + debt * math.exp(-rate * years) + equity
        for _ in range(100):          # the call rises with V: bisect for E
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _call(mid, sigma, debt, years, rate)[0] < equity else (lo, mid)
        v = (lo + hi) / 2
        delta = _call(v, sigma, debt, years, rate)[1]
        new = equity_vol * equity / (delta * v)
        if abs(new - sigma) < 1e-12:
            sigma = new
            break
        sigma = new
    else:
        raise ValueError("Merton model did not converge for these inputs")
    mu = rate if drift is None else drift
    distance = (math.log(v / debt) + (mu - sigma ** 2 / 2) * years) / (sigma * math.sqrt(years))
    return Merton(v, sigma, distance, float(cdf(-distance)))
