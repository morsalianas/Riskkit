import numpy as np
import pandas as pd
import pytest

from riskkit.backtest import (
    basel_traffic_light,
    christoffersen_independence,
    exceptions,
    kupiec_pof,
    rolling_var,
)


def test_kupiec_with_no_exceptions_matches_hand_computation():
    # LR = -2 * 250 * ln(0.99) = 5.0252 and chi2(1) survival ~ 0.0250
    lr, p_value = kupiec_pof(250, 0, 0.99)
    assert lr == pytest.approx(5.0252, abs=1e-3)
    assert p_value == pytest.approx(0.0250, abs=1e-3)


def test_kupiec_accepts_expected_rate_and_rejects_far_rates():
    _, p_expected = kupiec_pof(1000, 10, 0.99)
    assert p_expected > 0.99
    _, p_too_many = kupiec_pof(1000, 30, 0.99)
    assert p_too_many < 0.001


def test_kupiec_rejects_invalid_counts():
    with pytest.raises(ValueError):
        kupiec_pof(10, 11)


def test_christoffersen_detects_clustering():
    clustered = np.zeros(500, dtype=bool)
    for start in (50, 150, 250, 350):
        clustered[start : start + 5] = True
    spread = np.zeros(500, dtype=bool)
    spread[::25] = True  # 20 isolated exceptions
    _, p_clustered = christoffersen_independence(clustered)
    _, p_spread = christoffersen_independence(spread)
    assert p_clustered < 0.01
    assert p_spread > 0.05


def test_christoffersen_without_exceptions_is_uninformative():
    assert christoffersen_independence(np.zeros(100, dtype=bool)) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("count", "zone"), [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")]
)
def test_basel_zones(count, zone):
    assert basel_traffic_light(count) == zone


def test_rolling_var_uses_only_past_data():
    returns = pd.Series(np.random.default_rng(4).normal(0, 0.01, 400))
    forecasts = rolling_var(returns, "historical", window=100)
    assert len(forecasts) == 300
    assert forecasts.index[0] == 100

    changed = returns.copy()
    changed.iloc[250] = -0.5  # a crash on day 250 cannot affect the forecast made for day 250
    forecasts_changed = rolling_var(changed, "historical", window=100)
    assert forecasts_changed.loc[250] == pytest.approx(forecasts.loc[250])
    assert forecasts_changed.loc[251] > forecasts.loc[251]


def test_exceptions_flags_losses_beyond_var():
    returns = pd.Series([0.01, -0.03, -0.01, -0.05], index=[1, 2, 3, 4])
    var = pd.Series([0.02, 0.02, 0.02, 0.02], index=[1, 2, 3, 4])
    assert exceptions(returns, var).tolist() == [False, True, False, True]


def test_rolling_var_validates_inputs():
    returns = pd.Series(np.zeros(100))
    with pytest.raises(ValueError):
        rolling_var(returns, "magic")
    with pytest.raises(ValueError):
        rolling_var(returns, "historical", window=100)
    with pytest.raises(ValueError):
        rolling_var(returns, "historical", window=10)
