"""Tests de métricas por horizonte, señal por umbral y P&L del backtest."""
import numpy as np

from src.backtesting.engine import run_backtest
from src.backtesting.strategy import overlapping_exposure, threshold_signal
from src.evaluation.metrics import metrics_by_horizon, regression_metrics


def test_regression_metrics_perfect_prediction():
    y = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    m = regression_metrics(y, y)
    assert m["mse"] == 0.0 and m["mae"] == 0.0 and abs(m["r2"] - 1.0) < 1e-12
    assert abs(m["ic"] - 1.0) < 1e-12 and m["diracc"] == 1.0
    by_h = metrics_by_horizon(np.stack([y, -y], 1), np.stack([y, y], 1))
    assert by_h["diracc_h1"] == 1.0 and by_h["diracc_h65"] == 0.0 and abs(by_h["ic_h65"] + 1.0) < 1e-12


def test_threshold_signal_and_overlap():
    assert threshold_signal(np.array([2.0, -2.0, 0.1]), sigma=1.0, tau=0.5).tolist() == [1.0, -1.0, 0.0]
    np.testing.assert_allclose(overlapping_exposure(np.array([1.0, 1.0, -1.0, -1.0]), horizon=2), [1.0, 1.0, 0.0, -1.0])


def test_backtest_perfect_and_null_signals():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 500)
    perfect = run_backtest(r, np.sign(r), cost_bps=0.0)
    assert perfect.metrics["total_return"] > 0 and perfect.metrics["hit_rate"] == 1.0
    assert perfect.metrics["max_drawdown"] == 0.0
    null = run_backtest(r, np.zeros_like(r), cost_bps=0.0)
    assert np.allclose(null.equity, 1.0) and null.metrics["sharpe"] == 0.0
    assert abs(null.metrics["bh_total_return"] - (np.exp(r.sum()) - 1)) < 1e-12


def test_costs_subtract_exactly():
    res = run_backtest(np.zeros(3), np.array([1.0, 1.0, 0.0]), cost_bps=10.0)
    np.testing.assert_allclose(res.turnover, [1.0, 0.0, 1.0])
    assert abs(res.equity[-1] - np.exp(-0.002)) < 1e-12


def test_drawdown_recoge_la_caida_en_la_primera_barra():
    # R34: la curva de capital empieza en exp(r_0), ya después de la primera barra, así que
    # sin anteponer el capital inicial 1.0 el drawdown de la primera barra era invisible.
    r = np.array([-0.05, 0.0, 0.0])
    res = run_backtest(r, np.ones_like(r), cost_bps=0.0)
    assert abs(res.metrics["max_drawdown"] - (np.exp(-0.05) - 1.0)) < 1e-12
    assert abs(res.metrics["bh_max_drawdown"] - (np.exp(-0.05) - 1.0)) < 1e-12
    assert len(res.equity) == len(r)  # la serie dibujada no cambia de longitud
