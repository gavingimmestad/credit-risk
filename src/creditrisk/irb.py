"""Basel IRB capital: the asymptotic single risk factor formulas of CRE31 and CRE32."""

from __future__ import annotations

import math

from .stats import cdf, ppf

CONFIDENCE = 0.999
CLASSES = ("corporate", "mortgage", "revolving", "retail")
# Basel III input floors on PD; revolving here means qualifying revolving retail that revolves.
PD_FLOOR = {"corporate": 0.0005, "mortgage": 0.0005, "revolving": 0.001, "retail": 0.0005}


def correlation(asset_class: str, pd: float) -> float:
    """The supervisory asset correlation R: how much a borrower moves with the economy."""
    if asset_class == "corporate":
        w = (1 - math.exp(-50 * pd)) / (1 - math.exp(-50))
        return 0.12 * w + 0.24 * (1 - w)
    if asset_class == "mortgage":
        return 0.15
    if asset_class == "revolving":
        return 0.04
    if asset_class == "retail":
        w = (1 - math.exp(-35 * pd)) / (1 - math.exp(-35))
        return 0.03 * w + 0.16 * (1 - w)
    raise ValueError(f"asset class must be one of {', '.join(CLASSES)}")


def vasicek_quantile(q: float, pd: float, rho: float) -> float:
    """The q-quantile of the default rate of an infinitely fine one-factor portfolio."""
    return float(cdf((ppf(pd) + math.sqrt(rho) * ppf(q)) / math.sqrt(1 - rho)))


def vasicek_cdf(x, pd: float, rho: float):
    """P(default rate <= x) in the same portfolio."""
    return float(cdf((math.sqrt(1 - rho) * ppf(x) - ppf(pd)) / math.sqrt(rho)))


def capital(asset_class: str, pd: float, lgd: float, maturity: float = 2.5) -> float:
    """K, capital per unit of exposure: the 99.9% loss less the expected loss.

    Corporates get the maturity adjustment, with M floored at 1 year and capped at 5;
    retail does not. PD is floored first.
    """
    pd = max(pd, PD_FLOOR[asset_class])
    r = correlation(asset_class, pd)
    k = lgd * (vasicek_quantile(CONFIDENCE, pd, r) - pd)
    if asset_class == "corporate":
        b = (0.11852 - 0.05478 * math.log(pd)) ** 2
        m = min(max(maturity, 1.0), 5.0)
        k *= (1 + (m - 2.5) * b) / (1 - 1.5 * b)
    return k


def risk_weight(asset_class: str, pd: float, lgd: float, maturity: float = 2.5) -> float:
    """Risk-weighted assets per unit of exposure: 12.5 K, so 8% of it is K."""
    return 12.5 * capital(asset_class, pd, lgd, maturity)
