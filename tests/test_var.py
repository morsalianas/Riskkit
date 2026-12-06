import math

import numpy as np
import pytest

from riskkit.returns import portfolio_returns, prices_to_returns, synthetic_prices
from riskkit.var import (
    historical,
    monte_carlo,
    parametric_normal,
    parametric_normal_from_moments,
)


def test_parametric_matches_closed_form():
    result = parametric_normal_from_moments(mu=0.0, sigma=0.01, confidence=0.99)
    assert result.var == pytest.approx(0.01 * 2.326348, abs=1e-6)
    assert result.cvar == pytest.approx(0.01 * 2.665215, abs=1e-6)


def test_parametric_mean_lowers_var():
    flat = parametric_normal_from_moments(0.0, 0.01)
    drift = parametric_normal_from_moments(0.001, 0.01)
    assert drift.var == pytest.approx(flat.var - 0.001)


def test_horizon_scaling_is_square_root_of_time():
    one = parametric_normal_from_moments(0.0, 0.01, horizon=1)
    ten = parametric_normal_from_moments(0.0, 0.01, horizon=10)
    assert ten.var == pytest.approx(one.var * math.sqrt(10))
    assert ten.cvar == pytest.approx(one.cvar * math.sqrt(10))


def test_historical_on_known_distribution():
    returns = np.linspace(-0.05, 0.05, 101)  # losses range from -5% to +5%
    result = historical(returns, confidence=0.95)
    assert result.var == pytest.approx(0.045)
    assert result.cvar == pytest.approx(0.0475)


def test_cvar_is_never_below_var():
    rng = np.random.default_rng(0)
    returns = rng.standard_t(4, size=2000) * 0.01
    for confidence in (0.9, 0.95, 0.99):
        for result in (historical(returns, confidence), parametric_normal(returns, confidence)):
            assert result.cvar >= result.var


def test_higher_confidence_means_higher_var():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, 5000)
    assert historical(returns, 0.99).var > historical(returns, 0.95).var


def test_monte_carlo_converges_to_parametric_for_a_portfolio():
    returns = prices_to_returns(synthetic_prices(n_days=1000, df=50, stress_window=None))
    weights = [0.5, 0.3, 0.2]
    port = portfolio_returns(returns, weights)
    analytic = parametric_normal(port, 0.99)
    simulated = monte_carlo(returns, weights, 0.99, n_sims=400_000, seed=3)
    assert simulated.var == pytest.approx(analytic.var, rel=0.03)
    assert simulated.cvar == pytest.approx(analytic.cvar, rel=0.03)


def test_monte_carlo_is_reproducible_with_a_seed():
    returns = prices_to_returns(synthetic_prices(n_days=300))
    a = monte_carlo(returns, seed=11, n_sims=5_000)
    b = monte_carlo(returns, seed=11, n_sims=5_000)
    assert a == b


def test_monte_carlo_handles_perfectly_correlated_assets():
    base = np.random.default_rng(2).normal(0, 0.01, 500)
    data = np.column_stack([base, base])  # singular covariance matrix
    result = monte_carlo(data, [0.5, 0.5], n_sims=20_000, seed=5)
    assert result.var > 0


def test_fat_tails_make_historical_riskier_than_normal():
    returns = prices_to_returns(synthetic_prices(n_days=3000, df=3.5, stress_window=None, seed=9))
    port = portfolio_returns(returns)
    assert historical(port, 0.995).cvar > parametric_normal(port, 0.995).cvar


@pytest.mark.parametrize("confidence", [0.5, 1.0, 1.2, 0.0])
def test_invalid_confidence_is_rejected(confidence):
    with pytest.raises(ValueError):
        historical([0.01, -0.02, 0.0], confidence)


def test_invalid_horizon_and_inputs_are_rejected():
    with pytest.raises(ValueError):
        historical([0.01, -0.02], horizon=0)
    with pytest.raises(ValueError):
        historical([0.01])
    with pytest.raises(ValueError):
        historical([0.01, float("nan")])
    with pytest.raises(ValueError):
        monte_carlo(np.zeros((10, 2)), n_sims=10)
