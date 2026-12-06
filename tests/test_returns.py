import numpy as np
import pandas as pd
import pytest

from riskkit.returns import (
    load_prices_csv,
    portfolio_returns,
    prices_to_returns,
    synthetic_prices,
)


def test_prices_to_returns_simple_and_log():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
    simple = prices_to_returns(prices)
    assert simple["A"].tolist() == pytest.approx([0.10, -0.10])
    logs = prices_to_returns(prices, log=True)
    assert logs["A"].tolist() == pytest.approx(np.log([1.10, 0.90]))


def test_prices_to_returns_needs_two_points():
    with pytest.raises(ValueError):
        prices_to_returns(pd.DataFrame({"A": [100.0]}))


def test_portfolio_returns_weights():
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, -0.01]})
    port = portfolio_returns(returns, [0.5, 0.5])
    assert port.tolist() == pytest.approx([0.02, 0.005])
    assert portfolio_returns(returns).tolist() == pytest.approx(port.tolist())


@pytest.mark.parametrize("weights", [[0.5], [0.7, 0.7], [0.2, 0.2]])
def test_portfolio_returns_rejects_bad_weights(weights):
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, -0.01]})
    with pytest.raises(ValueError):
        portfolio_returns(returns, weights)


def test_synthetic_prices_is_reproducible_and_positive():
    a = synthetic_prices(n_days=300, n_assets=2, seed=7)
    b = synthetic_prices(n_days=300, n_assets=2, seed=7)
    c = synthetic_prices(n_days=300, n_assets=2, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)
    assert (a > 0).all().all()
    assert a.shape == (300, 2)


def test_synthetic_prices_rejects_invalid_df():
    with pytest.raises(ValueError):
        synthetic_prices(df=2.0)


def test_load_prices_csv_roundtrip(tmp_path):
    prices = synthetic_prices(n_days=50, n_assets=2)
    path = tmp_path / "prices.csv"
    prices.to_csv(path)
    loaded = load_prices_csv(path)
    assert loaded.shape == prices.shape
    assert loaded.index.is_monotonic_increasing


def test_load_prices_csv_rejects_non_positive_prices(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,A\n2024-01-01,10\n2024-01-02,-1\n")
    with pytest.raises(ValueError):
        load_prices_csv(path)


def test_load_prices_csv_missing_date_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("day,A\n2024-01-01,10\n")
    with pytest.raises(ValueError, match="date"):
        load_prices_csv(path)
