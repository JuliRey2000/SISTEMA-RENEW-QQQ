"""Dataset multimodal de ventanas (Sección 8.2 de la spec) e inyección sintética (10.4).

Cada muestra t contiene la ventana numérica [t-L+1, t] y, para las últimas M
velas, hasta K artículos por segmento (in/off) leídos del memmap de
embeddings. Las muestras sintéticas del GAN heredan los tensores de texto de
su ventana ancla. `MixedBatchSampler` sustituye una fracción rho de cada lote
por muestras sintéticas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler


def _to_ns(series: pd.Series) -> np.ndarray:
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def build_article_index(aligned: pd.DataFrame, grid_ts_close: pd.Series, k_in: int, k_off: int) -> tuple[np.ndarray, np.ndarray]:
    """Para cada vela y segmento, los K artículos más recientes (por ts_utc). -1 = relleno."""
    k_max = max(k_in, k_off)
    n = len(grid_ts_close)
    art_idx = np.full((n, 2, k_max), -1, dtype=np.int64)
    art_known = np.zeros((n, 2, k_max), dtype=np.float32)
    lookup = pd.Series(np.arange(n), index=_to_ns(grid_ts_close))
    df = aligned.sort_values("ts_utc", kind="stable")
    bar_pos = lookup.reindex(_to_ns(df["ts_close"])).to_numpy()
    df = df.assign(bar_pos=bar_pos).dropna(subset=["bar_pos"])
    df = df.assign(bar_pos=df["bar_pos"].astype(int), seg_i=(df["segment"] == "off").astype(int))
    for (pos, seg), group in df.groupby(["bar_pos", "seg_i"], sort=False):
        k = k_off if seg == 1 else k_in
        ids = group["article_id"].to_numpy()[-k:]
        known = group["time_known"].to_numpy()[-k:].astype(np.float32)
        art_idx[pos, seg, : len(ids)] = ids
        art_known[pos, seg, : len(ids)] = known
    return art_idx, art_known


def compute_candle_mean_cls(art_idx: np.ndarray, emb: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Media de los [CLS] por vela y segmento, (N, 2, d) float32; ceros si el bucket está vacío."""
    n, _, _ = art_idx.shape
    d = emb.shape[1]
    out = np.zeros((n, 2, d), dtype=np.float32)
    for start in range(0, n, chunk):
        idx = art_idx[start : start + chunk]
        mask = idx >= 0
        flat = np.where(mask, idx, 0).reshape(-1)
        vec = np.asarray(emb[flat], dtype=np.float32).reshape(idx.shape + (d,))
        vec[~mask] = 0.0
        count = mask.sum(axis=-1, keepdims=True).astype(np.float32)
        out[start : start + chunk] = vec.sum(axis=-2) / np.maximum(count, 1.0)
    return out


def valid_positions(features: np.ndarray, y: np.ndarray, lookback: int) -> np.ndarray:
    """Posiciones t con ventana [t-L+1, t] sin NaN en features y targets no NaN."""
    row_ok = ~np.isnan(features).any(axis=1)
    window_ok = pd.Series(row_ok.astype(float)).rolling(lookback).min().to_numpy() == 1.0
    y_ok = ~np.isnan(y).any(axis=1)
    return np.flatnonzero(window_ok & y_ok)


@dataclass
class SyntheticBank:
    x_num: np.ndarray  # (Ns, L, F) float32, ya escalado
    y: np.ndarray  # (Ns, 2) float32, estandarizado
    anchor_pos: np.ndarray  # (Ns,) posición de la ventana ancla real


class HybridDataset(Dataset):
    """Dataset multimodal híbrido con inyección sintética.

    Cada muestra contiene una ventana numérica de lookback velas [t-L+1, t]
    y embeddings de texto de las últimas M velas (text_window). Las posiciones
    deben derivarse de valid_positions() con el mismo lookback, garantizando
    que cada posición deja una ventana completa de lookback y text_window atrás.
    Las muestras sintéticas heredan los tensores de texto de su ancla real.
    """
    def __init__(self, x_num, y, positions, art_idx, art_known, emb, lookback: int, text_window: int, synthetic: SyntheticBank | None = None):
        if text_window > lookback:
            raise ValueError("text_window no puede superar lookback")
        self.x_num = np.asarray(x_num, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.positions = np.asarray(positions, dtype=np.int64)
        self.art_idx, self.art_known, self.emb = art_idx, art_known, emb
        self.lookback, self.text_window = lookback, text_window
        self.synthetic = synthetic
        self.n_real = len(self.positions)
        self.n_syn = 0 if synthetic is None else len(synthetic.y)
        self.d_emb = emb.shape[1]
        self.k_max = art_idx.shape[2]

        # Validar que cada posición deja ventana completa de lookback y texto
        min_pos = max(lookback, text_window) - 1
        if len(self.positions) > 0:
            if self.positions.min() < min_pos:
                raise ValueError(f"posición mínima {self.positions.min()} requiere >= {min_pos}")
            if self.positions.max() >= len(self.x_num):
                raise ValueError(f"posición máxima {self.positions.max()} fuera de rango [0, {len(self.x_num) - 1}]")
        if synthetic is not None and len(synthetic.anchor_pos) > 0:
            if synthetic.anchor_pos.min() < min_pos:
                raise ValueError(f"anclaje sintético mínimo {synthetic.anchor_pos.min()} requiere >= {min_pos}")
            if synthetic.anchor_pos.max() >= len(self.x_num):
                raise ValueError(f"anclaje sintético máximo {synthetic.anchor_pos.max()} fuera de rango [0, {len(self.x_num) - 1}]")

    def __len__(self) -> int:
        return self.n_real + self.n_syn

    def _text(self, t: int):
        sl = slice(t - self.text_window + 1, t + 1)
        idx = self.art_idx[sl]
        known = self.art_known[sl]
        mask = idx >= 0
        flat = np.where(mask, idx, 0).reshape(-1)
        vec = np.asarray(self.emb[flat], dtype=np.float16).reshape(self.text_window, 2, self.k_max, self.d_emb)
        vec[~mask] = 0
        return torch.from_numpy(vec), torch.from_numpy(mask.copy()), torch.from_numpy(known.astype(np.float32))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if i < self.n_real:
            t = int(self.positions[i])
            x = self.x_num[t - self.lookback + 1 : t + 1]
            y = self.y[t]
            is_syn = False
        else:
            j = i - self.n_real
            x = self.synthetic.x_num[j]
            y = self.synthetic.y[j]
            t = int(self.synthetic.anchor_pos[j])
            is_syn = True
        emb, mask, known = self._text(t)
        return {
            "x_num": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "text_emb": emb,
            "text_mask": mask,
            "text_known": known,
            "y": torch.from_numpy(np.asarray(y, dtype=np.float32)),
            "is_synthetic": torch.tensor(is_syn),
        }


class MixedBatchSampler(Sampler[list[int]]):
    """Cada lote lleva round(rho * B) índices sintéticos (>= n_real) y el resto reales sin repetición."""

    def __init__(self, n_real: int, n_syn: int, batch_size: int, rho: float, seed: int = 0):
        self.n_real, self.n_syn, self.batch_size, self.seed = n_real, n_syn, batch_size, seed
        self.n_syn_per_batch = int(round(rho * batch_size)) if n_syn > 0 else 0
        self.n_real_per_batch = max(batch_size - self.n_syn_per_batch, 1)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.n_real / self.n_real_per_batch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        real = rng.permutation(self.n_real)
        for start in range(0, self.n_real, self.n_real_per_batch):
            batch = real[start : start + self.n_real_per_batch].tolist()
            if self.n_syn_per_batch:
                syn = rng.choice(self.n_syn, self.n_syn_per_batch, replace=self.n_syn < self.n_syn_per_batch)
                batch += (self.n_real + syn).tolist()
            yield batch
