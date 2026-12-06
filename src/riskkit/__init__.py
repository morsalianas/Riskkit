"""riskkit: a small market-risk toolkit (VaR, CVaR, backtesting)."""

from riskkit.backtest import (
    basel_traffic_light,
    christoffersen_independence,
    kupiec_pof,
    rolling_var,
)
from riskkit.returns import (
    load_prices_csv,
    portfolio_returns,
    prices_to_returns,
    synthetic_prices,
)
from riskkit.var import (
    RiskResult,
    historical,
    monte_carlo,
    parametric_normal,
    parametric_normal_from_moments,
)

__version__ = "0.1.0"

__all__ = [
    "RiskResult",
    "__version__",
    "basel_traffic_light",
    "christoffersen_independence",
    "historical",
    "kupiec_pof",
    "load_prices_csv",
    "monte_carlo",
    "parametric_normal",
    "parametric_normal_from_moments",
    "portfolio_returns",
    "prices_to_returns",
    "rolling_var",
    "synthetic_prices",
]
