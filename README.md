# credit-risk

[![tests](https://github.com/gavingimmestad/credit-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/gavingimmestad/credit-risk/actions/workflows/tests.yml)

How much could a bank's loan book lose, and how much capital should it hold against that? **credit-risk** answers that question four ways, for a loan book in a CSV file:

| Method | What it gives you |
|---|---|
| **Basel IRB capital** | The regulatory formulas banks use under the internal ratings-based approach (Basel III, CRE31-32): asset correlations, PD floors, the maturity adjustment and risk-weighted assets for corporate, mortgage, revolving and other retail exposures. They match the Basel Committee's published risk weights to the hundredth of a percent |
| **Portfolio loss model** | A Monte Carlo multi-factor Gaussian copula: sectors that move together, single large names and pools of small loans. It gives expected loss, 99.9% value at risk, expected shortfall and economic capital, and splits the tail loss by sector and borrower |
| **CECL** | The lifetime expected credit loss US banks must reserve, next to the 12-month figure that IFRS 9 uses for performing loans |
| **Merton model** | A firm's default probability from its stock price: equity as a call option on its assets, solved for asset value and volatility, then the distance to default |

The IRB formula assumes a bank has very many small loans and that the whole economy is one factor. The portfolio model drops both assumptions. Comparing the two shows how much name concentration and sector diversification really matter for a particular book.

The only dependency is NumPy.

## Install

```bash
git clone https://github.com/gavingimmestad/credit-risk
cd credit-risk
pip install .
```

## Use

```bash
creditrisk book examples/loan_book.csv                    # the report
creditrisk book examples/loan_book.csv --sector-corr 1    # every sector moves together
creditrisk book examples/loan_book.csv --json             # every number
creditrisk merton --equity 4e9 --vol 0.45 --debt 9e9      # a firm's PD from its market value
```

The example is a made-up $957 million book:
- 150 corporate loans in six sectors, rated A to CCC, plus four large borrowers;
- pools of mortgages, credit cards, auto loans and small business loans.

```
credit-risk 0.1.0: 159 loans, exposure 957.0m

Basel IRB capital (Basel III PD floors, maturity adjustment for corporates)
  CLASS       LOANS  EXPOSURE      EL  CAPITAL      RWA      RW
  corporate     154     732.0     5.5     51.2    639.4   87.3%
  mortgage        2     125.0     0.2      2.3     29.1   23.3%
  revolving       1      30.0     1.1      2.2     27.2   90.8%
  retail          2      70.0     0.8      3.7     46.7   66.7%
  Capital 59.4m, 6.21% of exposure.

Portfolio model: 200,000 scenarios, 8 sectors, sector correlation 0.50
  Expected loss 7.6m, standard deviation 6.9m
  99.9% VaR 47.9m, expected shortfall 55.4m
  Economic capital (VaR less EL) 40.3m, against 45.6m if the book were one sector of very many small loans:
  name and sector concentration change capital by -12%.

Who the tail losses come from (contributions to expected shortfall)
  SECTOR                    EXPOSURE      EL  ES SHARE
  Agriculture                  120.2     1.3     20.6%
  Commercial real estate       155.8     0.7     19.0%
  Energy                       136.6     0.6     17.9%
  Retail trade                  92.7     1.3     16.0%
  Healthcare                   120.0     1.1      8.8%
  Consumer                     205.0     1.8      8.8%
  Manufacturing                106.7     0.5      7.5%
  Small business                20.0     0.3      1.5%

  LARGEST                                       EXPOSURE     PD  ES SHARE
  Large energy borrower 2 (BB)                      38.0  1.00%     11.1%
  Large commercial real estate borrower 1 (BB)      45.0  1.00%     10.4%
  Agriculture borrower 122 (B)                      26.7  4.00%      9.9%
  Large retail trade borrower 4 (B)                 25.0  4.00%      9.7%
  Commercial real estate borrower 020 (BB)          31.1  1.00%      4.7%

Loss allowance: CECL lifetime 18.0m (1.89%), 12-month 7.2m (0.75%)
```

With sectors half-correlated, diversification more than offsets the four big names, and capital comes out 12% under the formula's. Run it with `--sector-corr 1` and nothing diversifies: name concentration alone then adds 20% (economic capital of 54.7m against 45.6m). Basel's formula is blind to both effects, and that is why supervisors ask banks about concentration risk separately.

### The CSV

| Column | Meaning |
|---|---|
| `id`, `name`, `sector` | Labels; `id` must be unique. Loans in a sector share a risk factor |
| `class` | `corporate`, `mortgage`, `revolving` (credit cards and lines) or `retail` (other retail) |
| `ead` | Exposure at default |
| `pd` | One-year probability of default, as a decimal |
| `lgd` | Share of the exposure lost in a default |
| `maturity` | Years left |
| `rate` | Interest rate, for discounting CECL |
| `pool` | `yes` for a pool of many small, alike loans, `no` or a blank for one borrower |

### As a library

```python
from creditrisk import Loan, risk_weight, simulate, ecl, merton

risk_weight("corporate", pd=0.01, lgd=0.45, maturity=2.5)   # 0.9232
book = [Loan(id="1", name="Acme", sector="Energy", asset_class="corporate", ead=10e6,
             pd=0.01, lgd=0.45, maturity=3, rate=0.07)]
simulate(book, scenarios=100_000).var
ecl(book[0])                                               # lifetime expected loss
merton(equity=4e9, equity_vol=0.45, debt=9e9).pd
```

## Method

- **IRB.** K = LGD · [N((G(PD) + √R · G(0.999)) / √(1 − R)) − PD], times the maturity adjustment (1 + (M − 2.5) b) / (1 − 1.5 b) for corporates. RWA = 12.5 · K · EAD. The PD floors are 0.05%, or 0.10% for revolving retail.
- **Portfolio model.** Sector factors are Z_s = √ρ · G + √(1 − ρ) · η_s, all sharing one global factor G. A borrower defaults when √R · Z_s + √(1 − R) · ε < Φ⁻¹(PD), using its own Basel correlation R. With one sector and only small loans, this is exactly the IRB model; the tests check that the two agree.
  - Pools lose their conditional expected loss given the factor, so they never add name risk.
  - Expected shortfall is split by borrower with the Euler allocation E[Lᵢ | L ≥ VaR]. A second, identically seeded pass picks out the tail scenarios, so memory stays flat however many scenarios you run.
- **CECL.** Σ P(survive to year t − 1) · P(default in year t) · LGD · balance · discount. The PD is constant each year. Mortgage and other retail balances pay down in a straight line; corporates and cards stay drawn. Losses are discounted mid-year at the loan's rate.
- **Merton.** Equity is a call on the firm's assets V, struck at its debt D. The solver alternates between bisecting E = V N(d1) − D e^(−rT) N(d2) for V and updating σ_V = σ_E E / (N(d1) V) until they agree.

Simplifications:
- PDs are through-the-cycle inputs. Real CECL also needs reasonable and supportable economic forecasts.
- LGD is fixed rather than tied to the economy.
- Defaults are the only credit event, with no rating migration.

## Tests

```bash
python -m unittest discover -s tests -v
```

What the tests check:
- Risk weights against the Basel Committee's published table.
- Simulated pools against the Vasicek distribution in closed form.
- 2,000 single names against the formula, within sampling error.
- ES contributions add up to ES, and the same seed repeats exactly.
- Sector diversification lowers VaR.
- CECL against hand calculations.
- Merton round-trips its own inputs.

## References

- Basel Committee on Banking Supervision, *An Explanatory Note on the Basel II IRB Risk Weight Functions* (2005), and the Basel Framework, CRE31-32.
- Vasicek, O., *The Distribution of Loan Portfolio Value*, Risk (December 2002).
- Merton, R. C., *On the Pricing of Corporate Debt: The Risk Structure of Interest Rates*, Journal of Finance 29 (1974).
- Tasche, D., *Capital Allocation to Business Units and Sub-Portfolios: the Euler Principle* (2008).
- FASB, ASC 326 *Financial Instruments: Credit Losses* (CECL).

## License

MIT
