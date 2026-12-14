"""creditrisk book FILE, and creditrisk merton: credit risk from the command line."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .book import read_csv
from .merton import merton
from .report import text, to_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="creditrisk", description="Credit risk for a loan book: "
                                     "Basel IRB capital, a portfolio loss model, CECL, and Merton PDs.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    book = commands.add_parser("book", help="the report for a loan book in CSV")
    book.add_argument("file", help="see examples/loan_book.csv for the columns")
    book.add_argument("--sector-corr", type=float, default=0.5, help="how much sectors move together, 0-1 (0.5)")
    book.add_argument("--scenarios", type=int, default=200_000, help="Monte Carlo scenarios (200,000)")
    book.add_argument("--seed", type=int, default=7, help="random seed, for the same answer every run (7)")
    book.add_argument("--json", action="store_true", help="print every number as JSON")
    firm = commands.add_parser("merton", help="a firm's default probability from its stock market value")
    firm.add_argument("--equity", type=float, required=True, help="market value of equity")
    firm.add_argument("--vol", type=float, required=True, help="equity volatility, such as 0.45")
    firm.add_argument("--debt", type=float, required=True, help="debt due at the horizon")
    firm.add_argument("--years", type=float, default=1.0, help="horizon in years (1)")
    firm.add_argument("--rate", type=float, default=0.04, help="risk-free rate (0.04)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "merton":
            m = merton(args.equity, args.vol, args.debt, args.years, args.rate)
            print(f"Assets {m.assets:,.0f} at {m.asset_vol:.1%} volatility; distance to default "
                  f"{m.distance:.2f} standard deviations; risk-neutral PD {m.pd:.3%} over "
                  f"{args.years:g} year{'' if args.years == 1 else 's'}")
            return 0
        loans = read_csv(args.file)
        options = dict(sector_corr=args.sector_corr, scenarios=args.scenarios, seed=args.seed)
        sys.stdout.write(to_json(loans, **options) + "\n" if args.json else text(loans, **options))
        return 0
    except (OSError, ValueError) as exc:
        print(f"creditrisk: {exc}", file=sys.stderr)
        return 2
