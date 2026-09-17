"""Motor de backtest sobre retornos logarítmicos por vela.

retorno_estrategia_t = pos_t * ret_next_t - cost_bps * 1e-4 * |pos_t - pos_{t-1}|
donde ret_next_t es el retorno de la vela siguiente (el target y1 realizado).
Capital = exp(cumsum(retornos)). Sharpe anualizado con sqrt(bars_per_year).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BacktestResult:
    """Resultado del backtest con equity, retornos, turnover y métricas."""
    equity: np.ndarray
    strategy_returns: np.ndarray
    turnover: np.ndarray
    metrics: dict[str, float]


def _sharpe(returns: np.ndarray, bars_per_year: int) -> float:
    """Calcula el ratio de Sharpe anualizado."""
    sd = float(np.std(returns))
    return float(np.mean(returns) / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0


def _max_drawdown(equity: np.ndarray) -> float:
    """Drawdown máximo relativo al pico previo, contando el capital inicial 1.0 como pico.

    La serie `equity` empieza en `exp(r_0)`, ya después de la primera barra, así que por sí
    sola no puede mostrar una caída desde el capital inicial. Se antepone 1.0 solo para este
    cálculo; la serie que se devuelve y se dibuja no cambia de longitud.
    """
    equity = np.concatenate([[1.0], np.asarray(equity, dtype=float)])
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))


def run_backtest(ret_next, position, cost_bps: float = 1.0, bars_per_year: int = 3276) -> BacktestResult:
    """Ejecuta backtest sobre retornos logarítmicos y posiciones.

    Calcula:
    - Retornos de la estrategia: pos_t * ret_next_t - cost_bps * 1e-4 * turnover_t
    - Equity: exp(cumsum(strategy_returns))
    - Turnover: |pos_t - pos_{t-1}|
    - Métricas: total_return, sharpe, max_drawdown, hit_rate, turnover_mean, exposure_mean
    - Comparativas buy-and-hold: bh_total_return, bh_sharpe, bh_max_drawdown
    """
    r = np.asarray(ret_next, dtype=float)
    pos = np.asarray(position, dtype=float)
    prev = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev)
    strategy = pos * r - cost_bps * 1e-4 * turnover
    equity = np.exp(np.cumsum(strategy))
    bh_equity = np.exp(np.cumsum(r))
    active = pos != 0
    metrics = {
        "total_return": float(equity[-1] - 1.0),
        "sharpe": _sharpe(strategy, bars_per_year),
        "max_drawdown": _max_drawdown(equity),
        "hit_rate": float(np.mean(strategy[active] > 0)) if active.any() else float("nan"),
        "turnover_mean": float(np.mean(turnover)),
        "exposure_mean": float(np.mean(np.abs(pos))),
        "bh_total_return": float(bh_equity[-1] - 1.0),
        "bh_sharpe": _sharpe(r, bars_per_year),
        "bh_max_drawdown": _max_drawdown(bh_equity),
    }
    return BacktestResult(equity=equity, strategy_returns=strategy, turnover=turnover, metrics=metrics)
