"""Loading price data, computing returns and building portfolio return series."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_prices_csv(path: str | Path, date_col: str = "date") -> pd.DataFrame:
    """Load a CSV of asset prices: one date column, then one column per asset.

    Returns a DataFrame indexed by date, sorted ascending, with strictly positive prices.
    """
    frame = pd.read_csv(path)
    if date_col not in frame.columns:
        raise ValueError(f"Column '{date_col}' not found. Columns are: {list(frame.columns)}")
    frame[date_col] = pd.to_datetime(frame[date_col])
    prices = frame.set_index(date_col).sort_index()
    prices = prices.dropna(axis=1, how="all")
    if prices.empty:
        raise ValueError("The file contains no price columns.")
    if not (prices.apply(pd.to_numeric, errors="coerce") > 0).all().all():
        raise ValueError("Prices must be numeric and strictly positive (no gaps).")
    return prices.astype(float)


def prices_to_returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    """Convert prices to simple (default) or log returns."""
    if len(prices) < 2:
        raise ValueError("At least two price observations are required.")
    if log:
        returns = np.log(prices).diff()
    else:
        returns = prices.pct_change()
    return returns.dropna(how="any")


def portfolio_returns(returns: pd.DataFrame, weights: Sequence[float] | None = None) -> pd.Series:
    """Return series of a portfolio rebalanced daily to constant weights.

    With no weights given, the portfolio is equally weighted. Weights must sum to 1.
    """
    n_assets = returns.shape[1]
    w = _check_weights(weights, n_assets)
    return pd.Series(returns.to_numpy() @ w, index=returns.index, name="portfolio")


def _check_weights(weights: Sequence[float] | None, n_assets: int) -> np.ndarray:
    if weights is None:
        return np.full(n_assets, 1.0 / n_assets)
    w = np.asarray(weights, dtype=float)
    if w.shape != (n_assets,):
        raise ValueError(f"Expected {n_assets} weights, got {w.size}.")
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Weights must sum to 1 (they sum to {w.sum():.6f}).")
    return w


def synthetic_prices(
    n_days: int = 1500,
    n_assets: int = 3,
    seed: int = 42,
    df: float = 5.0,
    correlation: float = 0.4,
    annual_drift: float = 0.05,
    stress_window: tuple[float, float] | None = (0.70, 0.75),
    stress_multiplier: float = 2.5,
) -> pd.DataFrame:
    """Generate reproducible synthetic prices for demos and tests.

    Daily log returns follow a multivariate Student-t distribution (fat tails, ``df`` degrees of
    freedom, scaled to the target volatility) with a constant pairwise ``correlation``.
    Volatility is multiplied by ``stress_multiplier`` inside ``stress_window`` (given as fractions
    of the sample) to create a volatility cluster, which is what backtests should struggle with.
    """
    if n_days < 2 or n_assets < 1:
        raise ValueError("n_days must be >= 2 and n_assets >= 1.")
    if df <= 2:
        raise ValueError("df must be greater than 2 so that the variance exists.")
    if not -1.0 / max(n_assets - 1, 1) < correlation < 1.0:
        raise ValueError("correlation is outside the valid range.")

    rng = np.random.default_rng(seed)
    annual_vol = np.linspace(0.12, 0.25, n_assets) if n_assets > 1 else np.array([0.18])
    daily_vol = annual_vol / np.sqrt(TRADING_DAYS)

    corr = np.full((n_assets, n_assets), correlation)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)

    z = rng.standard_normal((n_days, n_assets)) @ chol.T
    chi = rng.chisquare(df, size=(n_days, 1)) / df
    shocks = z / np.sqrt(chi) * np.sqrt((df - 2.0) / df)  # unit variance, fat tails

    vol = np.tile(daily_vol, (n_days, 1))
    if stress_window is not None:
        start, end = (int(n_days * f) for f in stress_window)
        vol[start:end] *= stress_multiplier

    log_returns = annual_drift / TRADING_DAYS + shocks * vol
    prices = 100.0 * np.exp(np.cumsum(log_returns, axis=0))
    index = pd.bdate_range("2020-01-01", periods=n_days, name="date")
    columns = [f"ASSET_{i + 1}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=index, columns=columns)
