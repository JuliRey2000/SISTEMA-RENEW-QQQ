"""Figuras con matplotlib (backend Agg). Cada función devuelve una Figure sin mostrarla."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402


def plot_ffd_search(table: pd.DataFrame, chosen_d: float, threshold: float = 0.05) -> Figure:
    """Gráfico de búsqueda FFD: p-valor ADF y correlación vs orden de diferenciación."""
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(table["d"], table["pvalue"], marker="o", label="ADF p-valor")
    ax1.axhline(threshold, linestyle="--", color="gray", label=f"umbral {threshold}")
    ax1.axvline(chosen_d, linestyle=":", color="red", label=f"d elegido = {chosen_d:.2f}")
    ax1.set_xlabel("d")
    ax1.set_ylabel("p-valor ADF")
    ax2 = ax1.twinx()
    ax2.plot(table["d"], table["corr"], marker="s", color="green", label="corr con la serie original")
    ax2.set_ylabel("correlación")
    fig.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_equity(equity_strategy, equity_bh, title: str = "") -> Figure:
    """Gráfico de capital: estrategia vs comprar y mantener."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.asarray(equity_strategy), label="estrategia")
    ax.plot(np.asarray(equity_bh), label="comprar y mantener", alpha=0.7)
    ax.set_title(title)
    ax.set_ylabel("capital")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_pred_vs_real(y_true, y_pred, title: str = "") -> Figure:
    """Gráfico de predicción vs realidad con línea de identidad."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, color="red", linewidth=1)
    ax.set_xlabel("real")
    ax.set_ylabel("predicción")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_vsn_importance(names: list[str], weights: np.ndarray) -> Figure:
    """Gráfico de barras horizontales: importancia de variables VSN."""
    order = np.argsort(weights)
    fig, ax = plt.subplots(figsize=(6, max(3, 0.3 * len(names))))
    ax.barh([names[i] for i in order], np.asarray(weights)[order])
    ax.set_xlabel("peso medio VSN")
    fig.tight_layout()
    return fig


def plot_gate_over_time(gate_values: np.ndarray, title: str = "media de la compuerta de texto") -> Figure:
    """Gráfico de serie temporal: valores de la compuerta de texto."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(np.asarray(gate_values), linewidth=0.8)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_gan_pca(real: np.ndarray, synth: np.ndarray) -> Figure:
    """Gráfico PCA: distribución de secuencias reales vs sintéticas."""
    flat_real = np.asarray(real).reshape(len(real), -1)
    flat_synth = np.asarray(synth).reshape(len(synth), -1)
    pca = PCA(n_components=2).fit(flat_real)
    pr, ps = pca.transform(flat_real), pca.transform(flat_synth)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pr[:, 0], pr[:, 1], s=8, alpha=0.5, label="real")
    ax.scatter(ps[:, 0], ps[:, 1], s=8, alpha=0.5, label="sintético")
    ax.legend()
    ax.set_title("PCA de secuencias reales vs sintéticas")
    fig.tight_layout()
    return fig


def plot_gan_paths(real, synth, channel: int, n_paths: int = 5) -> Figure:
    """Gráfico de trayectorias: primeras n_paths de datos reales y sintéticos por canal."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, data, name in zip(axes, (real, synth), ("real", "sintético")):
        for path in np.asarray(data)[:n_paths]:
            ax.plot(path[:, channel], linewidth=0.8)
        ax.set_title(f"trayectorias {name} (canal {channel})")
    fig.tight_layout()
    return fig
