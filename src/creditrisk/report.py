"""The credit risk report for a loan book, as text or a dict."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from . import __version__
from .book import Loan
from .cecl import ecl
from .irb import CONFIDENCE, vasicek_quantile
from .portfolio import simulate


def summary(loans: list[Loan], sector_corr: float = 0.5, scenarios: int = 200_000,
            seed: int = 7) -> dict:
    if not any(loan.lgd for loan in loans):
        raise ValueError("every loan has an lgd of 0, so there are no losses to model")
    result = simulate(loans, sector_corr, scenarios, CONFIDENCE, seed)
    ead = sum(loan.ead for loan in loans)
    classes = defaultdict(lambda: np.zeros(5))
    for loan in loans:
        classes[loan.asset_class] += [1, loan.ead, loan.expected_loss, loan.irb_capital, 0]
    sectors = defaultdict(lambda: np.zeros(3))
    for loan, share in zip(loans, result.contributions):
        sectors[loan.sector] += [loan.ead, loan.expected_loss, share]
    # one factor and infinitely many small loans: what the IRB formula assumes, before the
    # maturity adjustment, so it compares like for like with the simulation
    asymptotic = sum(loan.lgd * loan.ead * (vasicek_quantile(CONFIDENCE, loan.floored_pd, loan.correlation)
                                           - loan.floored_pd) for loan in loans)
    top = np.argsort(result.contributions)[::-1][:5]
    return {
        "loans": len(loans),
        "exposure": ead,
        "irb": {cls: {"loans": int(v[0]), "exposure": v[1], "expected_loss": v[2], "capital": v[3],
                      "rwa": 12.5 * v[3]} for cls, v in classes.items()},
        "irb_capital": sum(v[3] for v in classes.values()),
        "model": {"scenarios": scenarios, "sector_corr": sector_corr, "confidence": CONFIDENCE,
                  "expected_loss": result.expected_loss, "sd": float(result.losses.std()),
                  "var": result.var, "es": result.es, "economic_capital": result.economic_capital,
                  "asymptotic_capital": asymptotic},
        "sectors": {name: {"exposure": v[0], "expected_loss": v[1], "es_contribution": v[2]}
                    for name, v in sorted(sectors.items(), key=lambda kv: -kv[1][2])},
        "top": [{"id": loans[i].id, "name": loans[i].name, "exposure": loans[i].ead,
                 "pd": loans[i].floored_pd, "es_contribution": float(result.contributions[i])}
                for i in top],
        "cecl": {"lifetime": sum(ecl(loan) for loan in loans),
                 "twelve_month": sum(ecl(loan, 1) for loan in loans)},
    }


def _m(x: float) -> str:
    return f"{x / 1e6:,.1f}m"


def text(loans: list[Loan], **options) -> str:
    s = summary(loans, **options)
    m = s["model"]
    out = [f"credit-risk {__version__}: {s['loans']} loans, exposure {_m(s['exposure'])}", "",
           "Basel IRB capital (Basel III PD floors, maturity adjustment for corporates)",
           f"  {'CLASS':<11}{'LOANS':>6}{'EXPOSURE':>10}{'EL':>8}{'CAPITAL':>9}{'RWA':>9}{'RW':>8}"]
    for cls, v in s["irb"].items():
        out.append(f"  {cls:<11}{v['loans']:>6}{v['exposure'] / 1e6:>10,.1f}{v['expected_loss'] / 1e6:>8,.1f}"
                   f"{v['capital'] / 1e6:>9,.1f}{v['rwa'] / 1e6:>9,.1f}{v['rwa'] / v['exposure']:>8.1%}")
    out += [f"  Capital {_m(s['irb_capital'])}, {s['irb_capital'] / s['exposure']:.2%} of exposure.", "",
            f"Portfolio model: {m['scenarios']:,} scenarios, {len(s['sectors'])} sectors, "
            f"sector correlation {m['sector_corr']:.2f}",
            f"  Expected loss {_m(m['expected_loss'])}, standard deviation {_m(m['sd'])}",
            f"  {m['confidence']:.1%} VaR {_m(m['var'])}, expected shortfall {_m(m['es'])}",
            f"  Economic capital (VaR less EL) {_m(m['economic_capital'])}, against "
            f"{_m(m['asymptotic_capital'])} if the book were one sector of very many small loans:",
            f"  name and sector concentration change capital by "
            f"{m['economic_capital'] / m['asymptotic_capital'] - 1:+.0%}.", "",
            "Who the tail losses come from (contributions to expected shortfall)",
            f"  {'SECTOR':<24}{'EXPOSURE':>10}{'EL':>8}{'ES SHARE':>10}"]
    out += [f"  {name:<24}{v['exposure'] / 1e6:>10,.1f}{v['expected_loss'] / 1e6:>8,.1f}"
            f"{v['es_contribution'] / m['es']:>10.1%}" for name, v in s["sectors"].items()]
    out += ["", f"  {'LARGEST':<44}{'EXPOSURE':>10}{'PD':>7}{'ES SHARE':>10}"]
    out += [f"  {t['name'][:44]:<44}{t['exposure'] / 1e6:>10,.1f}{t['pd']:>7.2%}"
            f"{t['es_contribution'] / m['es']:>10.1%}" for t in s["top"]]
    c = s["cecl"]
    out += ["", f"Loss allowance: CECL lifetime {_m(c['lifetime'])} ({c['lifetime'] / s['exposure']:.2%}), "
            f"12-month {_m(c['twelve_month'])} ({c['twelve_month'] / s['exposure']:.2%})"]
    return "\n".join(out) + "\n"


def to_json(loans: list[Loan], **options) -> str:
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, list):
            return [plain(v) for v in value]
        return value.item() if isinstance(value, np.generic) else value

    return json.dumps(plain(summary(loans, **options)), indent=2)
