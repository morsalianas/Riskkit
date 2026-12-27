"""Property-based tests: rules every VaR/CVaR estimate must satisfy, on generated inputs."""

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from riskkit.var import historical, monte_carlo, parametric_normal

# Absolute slack for floating-point rounding; daily returns below are at most 0.5 in size.
TOL = 1e-12

daily_return = st.floats(min_value=-0.5, max_value=0.5)
return_samples = st.lists(daily_return, min_size=2, max_size=100)
confidences = st.floats(min_value=0.51, max_value=0.999)
horizons = st.integers(min_value=1, max_value=30)


def _monte_carlo(returns, confidence, horizon=1):
    # A fixed seed gives every call the same shocks, so results are comparable.
    return monte_carlo(returns, confidence=confidence, horizon=horizon, n_sims=1_000, seed=0)


all_methods = pytest.mark.parametrize(
    "estimate",
    [historical, parametric_normal, _monte_carlo],
    ids=["historical", "parametric", "monte_carlo"],
)


@all_methods
@settings(deadline=None)
@given(returns=return_samples, confidence=confidences, horizon=horizons)
@example(returns=[0.0, 0.0], confidence=0.99, horizon=1)
@example(returns=[0.1, 0.1, 0.1], confidence=0.99, horizon=10)  # constant gains: negative VaR
def test_cvar_is_never_below_var(estimate, returns, confidence, horizon):
    result = estimate(returns, confidence, horizon)
    assert result.cvar >= result.var - TOL


@all_methods
@settings(deadline=None)
@given(returns=return_samples, levels=st.tuples(confidences, confidences).map(sorted))
@example(returns=[-0.05, 0.01, 0.02], levels=[0.95, 0.99])
def test_risk_never_decreases_with_confidence(estimate, returns, levels):
    low, high = (estimate(returns, level) for level in levels)
    assert high.var >= low.var - TOL
    assert high.cvar >= low.cvar - TOL


@settings(deadline=None)
@given(
    returns=return_samples,
    confidence=confidences,
    factor=st.floats(min_value=0.01, max_value=100),
)
@example(returns=[-0.05, 0.01, 0.02], confidence=0.99, factor=2.0)
def test_scaling_returns_scales_historical_var(returns, confidence, factor):
    base = historical(returns, confidence)
    scaled = historical(np.asarray(returns) * factor, confidence)
    assert scaled.var == pytest.approx(factor * base.var, rel=1e-9, abs=TOL * max(factor, 1))
