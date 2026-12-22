import contextlib
import io
import json
import math
import os
import tempfile
import unittest

import numpy as np

from creditrisk import (Loan, capital, correlation, ecl, merton, read_csv, risk_weight, simulate,
                        vasicek_cdf, vasicek_quantile)
from creditrisk.cli import main
from creditrisk.merton import _call
from creditrisk.report import text

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "loan_book.csv")


def loan(**kw):
    spec = dict(id="x", name="x", sector="s", asset_class="corporate", ead=1e6, pd=0.01, lgd=0.45,
                maturity=2.5, rate=0.07)
    spec.update(kw)
    return Loan(**spec)


class IrbTests(unittest.TestCase):
    def test_basel_published_risk_weights(self):
        # BCBS, An Explanatory Note on the Basel II IRB Risk Weight Functions: corporate, LGD 45%, M 2.5
        for pd, rw in ((0.001, 0.2965), (0.0025, 0.4947), (0.005, 0.6961), (0.01, 0.9232),
                       (0.10, 1.9309), (0.20, 2.3823)):
            self.assertAlmostEqual(risk_weight("corporate", pd, 0.45), rw, places=4, msg=pd)

    def test_correlations_and_floors(self):
        self.assertAlmostEqual(correlation("corporate", 1e-9), 0.24, places=6)
        self.assertAlmostEqual(correlation("corporate", 0.5), 0.12, places=6)
        self.assertEqual(correlation("mortgage", 0.03), 0.15)
        self.assertEqual(capital("corporate", 0.0001, 0.45), capital("corporate", 0.0005, 0.45))
        self.assertEqual(capital("revolving", 0.0005, 0.8), capital("revolving", 0.001, 0.8))
        with self.assertRaises(ValueError):
            correlation("sovereign", 0.01)

    def test_retail_capital_is_the_vasicek_tail(self):
        k = capital("mortgage", 0.02, 0.25)
        self.assertAlmostEqual(k, 0.25 * (vasicek_quantile(0.999, 0.02, 0.15) - 0.02), places=15)

    def test_maturity_adjustment(self):
        self.assertGreater(capital("corporate", 0.01, 0.45, 5), capital("corporate", 0.01, 0.45, 1))
        self.assertEqual(capital("corporate", 0.01, 0.45, 9), capital("corporate", 0.01, 0.45, 5))
        self.assertEqual(capital("retail", 0.01, 0.45, 9), capital("retail", 0.01, 0.45, 1))

    def test_vasicek_cdf_inverts_the_quantile(self):
        for q in (0.5, 0.99, 0.999):
            self.assertAlmostEqual(vasicek_cdf(vasicek_quantile(q, 0.02, 0.12), 0.02, 0.12), q, places=10)


class PortfolioTests(unittest.TestCase):
    def test_pools_in_one_sector_follow_vasicek(self):
        book = [loan(id=str(i), asset_class="retail", pd=0.02, ead=1e6, lgd=0.5, pool=True)
                for i in range(3)]
        r = simulate(book, scenarios=100_000, confidence=0.99, seed=1)
        exact = 3e6 * 0.5 * vasicek_quantile(0.99, 0.02, book[0].correlation)
        self.assertAlmostEqual(r.var / exact, 1, delta=0.03)
        self.assertAlmostEqual(r.expected_loss / (3e6 * 0.5 * 0.02), 1, delta=0.02)

    def test_many_single_names_approach_vasicek(self):
        book = [loan(id=str(i), pd=0.01, ead=1.0, lgd=1.0) for i in range(2000)]
        r = simulate(book, scenarios=20_000, confidence=0.99, seed=2)
        exact = 2000 * vasicek_quantile(0.99, 0.01, book[0].correlation)
        self.assertAlmostEqual(r.var / exact, 1, delta=0.06)

    def test_contributions_add_up_and_runs_repeat(self):
        book = [loan(id=str(i), sector=f"s{i % 3}", pd=0.005 * (1 + i % 4), ead=1e6 * (1 + i))
                for i in range(30)]
        a = simulate(book, scenarios=20_000, confidence=0.99, seed=3)
        b = simulate(book, scenarios=20_000, confidence=0.99, seed=3)
        self.assertAlmostEqual(a.contributions.sum(), a.es)
        self.assertGreaterEqual(a.es, a.var)
        np.testing.assert_array_equal(a.losses, b.losses)

    def test_sectors_diversify(self):
        book = [loan(id=str(i), sector=f"s{i % 5}", ead=1.0) for i in range(200)]
        apart = simulate(book, sector_corr=0.0, scenarios=50_000, confidence=0.99, seed=4)
        together = simulate(book, sector_corr=1.0, scenarios=50_000, confidence=0.99, seed=4)
        self.assertLess(apart.var, together.var)

    def test_bad_settings(self):
        with self.assertRaises(ValueError):
            simulate([loan()], sector_corr=1.5)
        with self.assertRaises(ValueError):
            simulate([loan()], scenarios=1000, confidence=0.999)


class CeclTests(unittest.TestCase):
    def test_one_year_bullet_by_hand(self):
        x = loan(pd=0.02, lgd=0.4, ead=100, maturity=1, rate=0.05)
        self.assertAlmostEqual(ecl(x), 0.02 * 0.4 * 100 / 1.05 ** 0.5)
        self.assertAlmostEqual(ecl(x, 1), ecl(x))

    def test_lifetime_exceeds_twelve_months_and_amortizing_less(self):
        bullet = loan(pd=0.02, maturity=5)
        amortizing = loan(asset_class="retail", pd=0.02, maturity=5)
        self.assertGreater(ecl(bullet), ecl(bullet, 1))
        self.assertLess(ecl(amortizing), ecl(bullet))
        self.assertAlmostEqual(ecl(amortizing, 1), ecl(bullet, 1))

    def test_partial_years(self):
        x = loan(pd=0.1, lgd=1, ead=1, maturity=0.5, rate=0)
        self.assertAlmostEqual(ecl(x), 1 - 0.9 ** 0.5)


class MertonTests(unittest.TestCase):
    def test_round_trip(self):
        v, sigma, debt, years, rate = 120.0, 0.25, 80.0, 1.0, 0.03
        equity, delta = _call(v, sigma, debt, years, rate)
        m = merton(equity, sigma * v * delta / equity, debt, years, rate)
        self.assertAlmostEqual(m.assets, v, places=6)
        self.assertAlmostEqual(m.asset_vol, sigma, places=8)
        d2 = (math.log(v / debt) + (rate - sigma ** 2 / 2) * years) / (sigma * math.sqrt(years))
        self.assertAlmostEqual(m.distance, d2, places=6)

    def test_more_leverage_more_risk(self):
        self.assertGreater(merton(40, 0.5, 100).pd, merton(80, 0.5, 100).pd)
        with self.assertRaises(ValueError):
            merton(-1, 0.4, 10)


class BookTests(unittest.TestCase):
    def test_example_loads_and_reports(self):
        loans = read_csv(EXAMPLE)
        out = text(loans, scenarios=20_000)
        self.assertIn("Loss allowance", out)
        out.encode("ascii")

    def test_bad_loans(self):
        for bad in (dict(pd=0), dict(pd=1.5), dict(lgd=1.2), dict(ead=-5), dict(asset_class="bond"),
                    dict(rate=7.0), dict(maturity=0)):
            with self.assertRaises(ValueError, msg=bad):
                loan(**bad)

    def test_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "book.csv")
            header = "id,name,sector,class,ead,pd,lgd,maturity,rate,pool\n"
            for content in ("", "id,name\n1,x\n", header + "1,x,s,corporate,lots,0.01,0.4,2,0.07,no\n",
                            header + "1,x,s,corporate,1,0.01,0.4,2,0.07,no\n" * 2,
                            header + "1,x,s,corporate,1,0.01,0.4,2,0.07\n",       # its last column is missing
                            header + "1,x,s,corporate,1,0.01,0.4,2,0.07,ys\n",    # a pool or not?
                            header + "1,x,s,corporate,1,0.01,0,2,0.07,no\n"):     # nothing to lose
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(content)
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main(["book", path]), 2)
                self.assertIn("creditrisk:", err.getvalue())

    def test_pool_is_yes_or_no_however_it_is_put(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "book.csv")
            for text, pool in (("yes", True), ("Y", True), ("TRUE", True), ("no", False), ("N", False), ("", False)):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("id,name,sector,class,ead,pd,lgd,maturity,rate,pool\n"
                                 f"1,x,s,corporate,1,0.01,0.4,2,0.07,{text}\n")
                self.assertIs(read_csv(path)[0].pool, pool, text)

    def test_reads_what_excel_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "book.csv")
            with open(EXAMPLE, encoding="utf-8") as source, open(path, "w", encoding="utf-8-sig") as handle:
                handle.write(source.read())      # "CSV UTF-8" starts with a byte order mark
            self.assertEqual(read_csv(path), read_csv(EXAMPLE))
            with open(path, "w", encoding="cp1252") as handle:      # plain "CSV", on Windows
                handle.write("id,name,sector,class,ead,pd,lgd,maturity,rate,pool\n"
                             "1,Müller,s,corporate,1,0.01,0.4,2,0.07,no\n")
            with self.assertRaisesRegex(ValueError, "save it as CSV UTF-8"):
                read_csv(path)

    def test_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["book", EXAMPLE, "--scenarios", "20000", "--json"]), 0)
            self.assertEqual(main(["merton", "--equity", "4e9", "--vol", "0.45", "--debt", "9e9"]), 0)
        data = json.loads(out.getvalue().split("\nAssets")[0])
        self.assertEqual(data["loans"], 159)
        self.assertIn("distance to default", out.getvalue())


if __name__ == "__main__":
    unittest.main()
