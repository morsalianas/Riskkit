# riskkit

A small, tested Python toolkit for **market risk**: Value-at-Risk (VaR), Conditional VaR (Expected
Shortfall) and **backtesting** of VaR models. It estimates risk three ways, compares them on the
same portfolio and tests whether a VaR model can be trusted.

It started from my quantitative finance studies (VaR, CVaR, Basel III backtesting) and my day job
in banking and insurance data, where numbers must be correct and explainable.

## Features

- **Three VaR/CVaR estimators**
  - *Historical simulation*: no distribution assumption, uses observed returns.
  - *Parametric (variance-covariance)*: closed form under normal returns.
  - *Monte Carlo*: multivariate normal simulation with the portfolio's covariance matrix.
- **Backtesting without look-ahead bias**: rolling one-day-ahead forecasts, Kupiec
  proportion-of-failures test, Christoffersen independence test and the Basel traffic-light zones.
- **Reproducible synthetic data** with fat tails and a volatility stress period, to demo the
  differences between models without any data download.
- **Command-line tool** and a **plain Python API**.
- Pure `numpy` + `pandas`: the normal distribution and chi-square p-values use only the standard
  library, so there is no SciPy dependency.

## Installation

```bash
git clone https://github.com/morsalianas/Riskkit.git
cd Riskkit
pip install -e ".[dev]"
pytest
```

Python 3.9 or newer.

## Quick start

```bash
riskkit generate-data                       # writes data/sample_prices.csv (3 assets, 1500 days)
riskkit var data/sample_prices.csv --weights 0.5 0.3 0.2
riskkit backtest data/sample_prices.csv --weights 0.5 0.3 0.2 --method historical
```

Output on the bundled synthetic data (seed 42):

```text
99.0% VaR / CVaR over 1 day(s), 1499 observations
method               VaR      CVaR
historical       2.4354%   3.4546%
parametric       2.0649%   2.3657%
monte_carlo      2.0602%   2.3611%
```

Returns are fat-tailed, so the normal-based models understate the tail: the historical CVaR is
about 46% above the parametric one, while the VaR gap is smaller.

```text
Backtest of parametric VaR (99.0%, window 250)
  observations        : 1249
  exceptions          : 21 (expected 12.49)
  Kupiec POF          : LR=4.862  p=0.0275
  Christoffersen ind. : LR=3.913  p=0.0479
```

The parametric model produces too many exceptions and they cluster in the stress period, so both
tests reject it at the 5% level. The historical model passes both (16 exceptions, Kupiec p=0.34).

### Python API

```python
from riskkit import (
    load_prices_csv, prices_to_returns, portfolio_returns,
    historical, parametric_normal, monte_carlo, rolling_var,
)

returns = prices_to_returns(load_prices_csv("data/sample_prices.csv"))
portfolio = portfolio_returns(returns, [0.5, 0.3, 0.2])

print(historical(portfolio, confidence=0.99, horizon=10))
print(monte_carlo(returns, [0.5, 0.3, 0.2], confidence=0.99, n_sims=200_000, seed=1))
forecasts = rolling_var(portfolio, method="historical", window=250)
```

## Methodology

All inputs are returns and all outputs are losses, as positive fractions of portfolio value.

- **Historical**: VaR is the empirical quantile of losses at the confidence level; CVaR is the
  mean of the losses at or beyond it.
- **Parametric**: with daily mean `mu`, volatility `sigma`, horizon `h` and `z` the standard normal
  quantile at confidence `c`:
  - `VaR = -mu*h + sigma*sqrt(h) * z`
  - `CVaR = -mu*h + sigma*sqrt(h) * phi(z) / (1 - c)`
- **Monte Carlo**: asset returns are drawn from a multivariate normal with the sample mean vector
  and covariance matrix, scaled to the horizon, then combined with the portfolio weights.
- **Kupiec POF**: likelihood-ratio test that the exception rate equals `1 - c`.
- **Christoffersen independence**: likelihood-ratio test that an exception today does not make an
  exception tomorrow more likely.
- **Basel zones** (99% VaR, last 250 days): green 0-4 exceptions, yellow 5-9, red 10 or more.

## Design decisions

- **Losses are positive numbers.** It removes sign confusion between VaR and returns; CVaR >= VaR is
  enforced and tested.
- **No look-ahead.** The forecast for day *t* only sees returns before *t*; a test changes a future
  return and checks the past forecast does not move.
- **Eigen-decomposition instead of Cholesky** for Monte Carlo, so perfectly correlated assets
  (a singular covariance matrix) still work.
- **Standard library for the maths** (`statistics.NormalDist`, `math.erfc`) to keep the install
  light; results are checked against hand-computed values in the tests.
- **Errors, not tracebacks**, in the CLI: invalid weights, missing files or bad confidence levels
  return exit code 2 with a clear message.

## Limitations

- Multi-day horizons use square-root-of-time scaling, which assumes independent returns.
- The Monte Carlo model is normal, so it shares the parametric model's tail weakness.
- Portfolios are rebalanced daily to constant weights; there are no transaction costs.
- The bundled data is synthetic and for demonstration only. This is not investment advice.

## Roadmap

- [ ] EWMA volatility (RiskMetrics) and GARCH(1,1) forecasts
- [ ] Student-t and filtered historical simulation
- [ ] Expected Shortfall backtest
- [ ] Plots: loss distribution with VaR/CVaR markers, exceptions over time
- [ ] Loader for downloaded market data with missing-value handling

## Project layout

```text
src/riskkit/
  returns.py    load prices, compute returns, portfolio series, synthetic data
  var.py        historical, parametric and Monte-Carlo VaR/CVaR
  backtest.py   rolling VaR, Kupiec, Christoffersen, Basel zones
  cli.py        command-line interface
tests/          41 tests (pytest), run in CI on Python 3.10-3.12
```

## License

MIT
