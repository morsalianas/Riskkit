"""Value-at-Risk (VaR) and Conditional VaR (CVaR / Expected Shortfall) estimators.

Conventions
-----------
* Inputs are *returns* (e.g. -0.02 for a 2% loss); outputs are *losses* expressed as positive
  fractions of portfolio value. A 99% 1-day VaR of 0.025 means: with 99% confidence the loss over
  one day will not exceed 2.5%.
* CVaR is the expected loss given that the loss is at least the VaR (always >= VaR).
* Multi-day horizons use square-root-of-time scaling for the volatility (and linear scaling for
  the mean) in the parametric and Monte-Carlo methods, and square-root-of-time scaling of the
  one-day figures for the historical method. This assumes i.i.d. returns, which is a known
  simplification (see the README).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from riskkit.returns import _check_weights

_NORMAL = NormalDist()


@dataclass(frozen=True)
class RiskResult:
    """Outcome of a risk estimate. ``var`` and ``cvar`` are positive loss fractions."""

    method: str
    confidence: float
    horizon: int
    var: float
    cvar: float

    def as_dict(self) -> dict:
        return asdict(self)


def _validate(confidence: float, horizon: int) -> None:
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0.5 and 1 (e.g. 0.99).")
    if horizon < 1 or int(horizon) != horizon:
        raise ValueError("horizon must be a positive integer number of days.")


def _empirical_tail(losses: np.ndarray, confidence: float) -> tuple[float, float]:
    """VaR = empirical quantile of losses; CVaR = mean of the losses beyond it."""
    var = float(np.quantile(losses, confidence))
    cvar = float(losses[losses >= var].mean())
    return var, cvar


def historical(returns: Sequence[float] | pd.Series, confidence: float = 0.99, horizon: int = 1):
    """Historical-simulation VaR/CVaR: no distributional assumption, uses observed returns."""
    _validate(confidence, horizon)
    r = np.asarray(returns, dtype=float)
    if r.size < 2 or not np.isfinite(r).all():
        raise ValueError("returns must contain at least 2 finite values.")
    var, cvar = _empirical_tail(-r, confidence)
    scale = math.sqrt(horizon)
    return RiskResult("historical", confidence, horizon, var * scale, cvar * scale)


def parametric_normal_from_moments(
    mu: float, sigma: float, confidence: float = 0.99, horizon: int = 1
) -> RiskResult:
    """Closed-form VaR/CVaR when daily returns ~ Normal(mu, sigma^2).

    VaR  = -mu*h + sigma*sqrt(h) * z_c
    CVaR = -mu*h + sigma*sqrt(h) * phi(z_c) / (1 - c)
    where z_c is the standard normal quantile at confidence c and phi its density.
    """
    _validate(confidence, horizon)
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    z = _NORMAL.inv_cdf(confidence)
    scaled_sigma = sigma * math.sqrt(horizon)
    var = -mu * horizon + scaled_sigma * z
    cvar = -mu * horizon + scaled_sigma * _NORMAL.pdf(z) / (1.0 - confidence)
    return RiskResult("parametric", confidence, horizon, var, cvar)


def parametric_normal(
    returns: Sequence[float] | pd.Series, confidence: float = 0.99, horizon: int = 1
) -> RiskResult:
    """Parametric (variance-covariance) VaR/CVaR with moments estimated from the sample."""
    r = np.asarray(returns, dtype=float)
    if r.size < 2 or not np.isfinite(r).all():
        raise ValueError("returns must contain at least 2 finite values.")
    return parametric_normal_from_moments(float(r.mean()), float(r.std(ddof=1)), confidence, horizon)


def monte_carlo(
    asset_returns: pd.DataFrame | np.ndarray,
    weights: Sequence[float] | None = None,
    confidence: float = 0.99,
    horizon: int = 1,
    n_sims: int = 100_000,
    seed: int | None = None,
) -> RiskResult:
    """Monte-Carlo VaR/CVaR for a portfolio.

    Asset returns are simulated from a multivariate normal with the sample mean vector and
    covariance matrix (scaled to the horizon), then aggregated with the portfolio weights.
    The covariance factor comes from an eigen-decomposition, so it also works when the matrix is
    only positive semi-definite (e.g. perfectly correlated assets).
    """
    _validate(confidence, horizon)
    if n_sims < 1_000:
        raise ValueError("n_sims should be at least 1,000 for a stable estimate.")
    data = np.asarray(asset_returns, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape[0] < 2 or not np.isfinite(data).all():
        raise ValueError("asset_returns must contain at least 2 finite rows.")
    w = _check_weights(weights, data.shape[1])

    mean = data.mean(axis=0) * horizon
    cov = np.atleast_2d(np.cov(data, rowvar=False, ddof=1)) * horizon
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))

    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_sims, data.shape[1]))
    simulated = mean + shocks @ factor.T
    losses = -(simulated @ w)
    var, cvar = _empirical_tail(losses, confidence)
    return RiskResult("monte_carlo", confidence, horizon, var, cvar)
