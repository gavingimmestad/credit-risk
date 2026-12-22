# Changelog

## Unreleased

- Loan books saved by Excel as "CSV UTF-8" can be read.
- A row with a missing column, and a book where nothing can be lost (every LGD is 0), give a clear error instead of a crash. So does a file in another encoding.
- `pool` also takes `y` and `n`, a blank means no, and anything else is an error. It used to count as `no`, which made a pool of small loans one big borrower.

## 0.1.0 (2026-12-14)

- Basel III IRB capital for corporate, mortgage, revolving and other retail exposures, checked against the Basel Committee's table.
- Monte Carlo portfolio loss model: sector factors, single names and pools, VaR, expected shortfall, economic capital and Euler contributions.
- CECL lifetime and 12-month expected credit loss.
- Merton distance to default and PD from equity value and volatility.
- `creditrisk book FILE` and `creditrisk merton`, with an example loan book.
