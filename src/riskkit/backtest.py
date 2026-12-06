"""Backtesting of VaR forecasts: rolling estimates, exception tests and Basel zones."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from riskkit.var import historical, parametric_normal

_ESTIMATORS: dict[str, Callable] = {
    "historical": historical,
    "parametric": parametric_normal,
}


def rolling_var(
    returns: pd.Series,
    method: str = "historical",
    window: int = 250,
    confidence: float = 0.99,
) -> pd.Series:
    """One-day-ahead VaR forecasts.

    The forecast for day t uses only the ``window`` returns that precede t, so there is no
    look-ahead bias. The first ``window`` days have no forecast and are dropped.
    """
    if method not in _ESTIMATORS:
        raise ValueError(f"Unknown method '{method}'. Choose from {sorted(_ESTIMATORS)}.")
    if window < 30:
        raise ValueError("window must be at least 30 observations.")
    if len(returns) <= window:
        raise ValueError(f"Need more than {window} returns to backtest, got {len(returns)}.")

    estimator = _ESTIMATORS[method]
    values = returns.to_numpy(dtype=float)
    forecasts = np.empty(len(values) - window)
    for i, t in enumerate(range(window, len(values))):
        forecasts[i] = estimator(values[t - window : t], confidence=confidence).var
    return pd.Series(forecasts, index=returns.index[window:], name=f"{method}_var")


def exceptions(returns: pd.Series, var_forecasts: pd.Series) -> pd.Series:
    """Boolean series: True on days where the realized loss exceeded the VaR forecast."""
    aligned = returns.loc[var_forecasts.index]
    return (-aligned > var_forecasts).rename("exception")


def _xlogy(x: float, y: float) -> float:
    """x * ln(y) with the convention 0 * ln(0) = 0."""
    return 0.0 if x == 0 else x * math.log(y)


def _chi2_sf_1dof(statistic: float) -> float:
    """Survival function of a chi-square with 1 degree of freedom."""
    return math.erfc(math.sqrt(max(statistic, 0.0) / 2.0))


def kupiec_pof(n_obs: int, n_exceptions: int, confidence: float = 0.99) -> tuple[float, float]:
    """Kupiec proportion-of-failures test (unconditional coverage).

    H0: the exception rate equals 1 - confidence. Returns (LR statistic, p-value); a small
    p-value means the model under- or over-states risk.
    """
    if not 0 <= n_exceptions <= n_obs or n_obs < 1:
        raise ValueError("Need 0 <= n_exceptions <= n_obs and n_obs >= 1.")
    p = 1.0 - confidence
    x, n = n_exceptions, n_obs
    observed = x / n
    log_l0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    log_l1 = _xlogy(n - x, 1 - observed) + _xlogy(x, observed)
    lr = -2.0 * (log_l0 - log_l1)
    return lr, _chi2_sf_1dof(lr)


def christoffersen_independence(hits: pd.Series | np.ndarray) -> tuple[float, float]:
    """Christoffersen independence test: are exceptions clustered in time?

    H0: an exception today is independent of an exception yesterday. Returns
    (LR statistic, p-value). With no exceptions at all the test is uninformative: (0, 1).
    """
    h = np.asarray(hits, dtype=bool)
    if h.size < 2:
        raise ValueError("Need at least 2 observations.")
    prev, curr = h[:-1], h[1:]
    n00 = int(np.sum(~prev & ~curr))
    n01 = int(np.sum(~prev & curr))
    n10 = int(np.sum(prev & ~curr))
    n11 = int(np.sum(prev & curr))

    total_01 = n01 + n11
    total = n00 + n01 + n10 + n11
    if total_01 == 0 or total_01 == total:
        return 0.0, 1.0

    pi = total_01 / total
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0

    log_l0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    log_l1 = (
        _xlogy(n00, 1 - pi01)
        + _xlogy(n01, pi01)
        + _xlogy(n10, 1 - pi11)
        + _xlogy(n11, pi11)
    )
    lr = -2.0 * (log_l0 - log_l1)
    return lr, _chi2_sf_1dof(lr)


def basel_traffic_light(n_exceptions: int) -> str:
    """Basel traffic-light zone for a 99% 1-day VaR backtested over the last 250 days.

    Green: 0-4 exceptions, yellow: 5-9, red: 10 or more.
    """
    if n_exceptions < 0:
        raise ValueError("n_exceptions must be non-negative.")
    if n_exceptions <= 4:
        return "green"
    if n_exceptions <= 9:
        return "yellow"
    return "red"
