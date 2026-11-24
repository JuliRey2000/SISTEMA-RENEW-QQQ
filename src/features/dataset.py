"""Dataset multimodal de ventanas (Sección 8.2 / Fase 8, S=4 segmentos) e inyección sintética (10.4).

Cada muestra t contiene la ventana numérica [t-L+1, t] y, para las últimas M
velas, hasta K_s artículos por segmento s en {company_in, company_off, macro_in, macro_off}
leídos del memmap de embeddings junto con su peso `entity_weight`. Las muestras sintéticas
del GAN heredan los tensores de texto de su ventana ancla.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

SEGMENTS: tuple[str, ...] = ("company_in", "company_off", "macro_in", "macro_off")
_LEGACY_SEG_MAP = {"in": "company_in", "off": "company_off"}


def _to_ns(series: pd.Series) -> np.ndarray:
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def resolve_k_by_segment(
    k_by_segment: Mapping[str, int] | object | int | None = None,
    k_off: int | None = None,
    *,
    k_in: int | None = None,
    segments: tuple[str, ...] = SEGMENTS,
) -> dict[str, int]:
    """Extrae el diccionario `{segment: k}` desde `cfg.news`, un dict o argumentos `k_in`/`k_off`."""
    if isinstance(k_by_segment, int):
        k_in = k_by_segment
        k_by_segment = None
    if k_by_segment is not None:
        get_fn = k_by_segment.get if isinstance(k_by_segment, Mapping) else lambda key, default=None: getattr(k_by_segment, key, default)
        out: dict[str, int] = {}
        fallback_in = int(get_fn("k_in", k_in or 8) or 8)
        fallback_off = int(get_fn("k_off", k_off or 16) or 16)
        for seg in segments:
            val = get_fn(seg, None)
            if val is None:
                val = get_fn(f"k_{seg}", None)
            if val is None:
                val = fallback_off if seg.endswith("_off") else fallback_in
            out[seg] = int(val)
        return out
    ki = int(k_in if k_in is not None else 8)
    ko = int(k_off if k_off is not None else 16)
    return {seg: (ko if seg.endswith("_off") else ki) for seg in segments}


def build_article_index(
    aligned: pd.DataFrame,
    grid_ts_close: pd.Series,
    k_by_segment: Mapping[str, int] | object | int | None = None,
    k_off: int | None = None,
    *,
    k_in: int | None = None,
    segments: tuple[str, ...] = SEGMENTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada vela y segmento (S=4), los K_s artículos más recientes.

    Los empates de instante son la norma, no la excepción: todos los artículos solo-fecha
    de un día comparten `ts_effective`. Se desempata por `entity_weight` (sobreviven los de
    mayor peso) y después por un hash determinista de `article_id`. Antes decidía el orden
    de entrada, que hereda el orden casi alfabético del CSV de FNSPID: AAPL y AMZN
    conservaban el 3-4 % de sus artículos y REGN el 90 %.

    Devuelve `(art_idx, art_known, art_weight)` de forma `(N, S, k_max)`:
    - `art_idx`: `int64`, `-1` en posiciones de relleno.
    - `art_known`: `float32`, `0.0` en relleno.
    - `art_weight`: `float32` con `entity_weight` (`1.0` por defecto y en relleno).
    """
    k_map = resolve_k_by_segment(k_by_segment, k_off, k_in=k_in, segments=segments)
    k_max = max(k_map.values())
    n = len(grid_ts_close)
    s_count = len(segments)
    art_idx = np.full((n, s_count, k_max), -1, dtype=np.int64)
    art_known = np.zeros((n, s_count, k_max), dtype=np.float32)
    art_weight = np.ones((n, s_count, k_max), dtype=np.float32)
    if aligned.empty:
        return art_idx, art_known, art_weight

    lookup = pd.Series(np.arange(n), index=_to_ns(grid_ts_close))
    sort_col = "ts_effective" if "ts_effective" in aligned.columns else "ts_utc"
    tiebreak = (aligned["article_id"].to_numpy(dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    sort_keys = [sort_col, "entity_weight", "_tiebreak"] if "entity_weight" in aligned.columns else [sort_col, "_tiebreak"]
    df = aligned.assign(_tiebreak=tiebreak).sort_values(sort_keys, kind="stable")
    bar_pos = lookup.reindex(_to_ns(df["ts_close"])).to_numpy()
    df = df.assign(bar_pos=bar_pos).dropna(subset=["bar_pos"])
    if df.empty:
        return art_idx, art_known, art_weight

    seg_names = df["segment"].astype(str).replace(_LEGACY_SEG_MAP)
    seg_to_idx = {seg: i for i, seg in enumerate(segments)}
    seg_i = seg_names.map(seg_to_idx)
    df = df.assign(bar_pos=df["bar_pos"].astype(int), seg_i=seg_i).dropna(subset=["seg_i"])
    df = df.assign(seg_i=df["seg_i"].astype(int))
    has_weight = "entity_weight" in df.columns

    for (pos, seg), group in df.groupby(["bar_pos", "seg_i"], sort=False):
        k = k_map[segments[int(seg)]]
        ids = group["article_id"].to_numpy()[-k:]
        known = group["time_known"].to_numpy()[-k:].astype(np.float32)
        weights = group["entity_weight"].to_numpy()[-k:].astype(np.float32) if has_weight else np.ones(len(ids), dtype=np.float32)
        m = len(ids)
        art_idx[pos, seg, :m] = ids
        art_known[pos, seg, :m] = known
        art_weight[pos, seg, :m] = weights
    return art_idx, art_known, art_weight


def compute_candle_mean_cls(art_idx: np.ndarray, emb: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Media de los [CLS] por vela y segmento, (N, S, d) float32; ceros si el bucket está vacío."""
    n, s_count, _ = art_idx.shape
    d = emb.shape[1]
    out = np.zeros((n, s_count, d), dtype=np.float32)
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
    """Dataset multimodal híbrido con inyección sintética y S segmentos."""

    def __init__(
        self,
        x_num,
        y,
        positions,
        art_idx,
        art_known,
        emb,
        lookback: int,
        text_window: int,
        synthetic: SyntheticBank | None = None,
        art_weight: np.ndarray | None = None,
    ):
        if text_window > lookback:
            raise ValueError("text_window no puede superar lookback")
        self.x_num = np.asarray(x_num, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.positions = np.asarray(positions, dtype=np.int64)
        self.art_idx, self.art_known, self.emb = art_idx, art_known, emb
        self.art_weight = np.ones_like(art_known, dtype=np.float32) if art_weight is None else np.asarray(art_weight, dtype=np.float32)
        self.lookback, self.text_window = lookback, text_window
        self.synthetic = synthetic
        self.n_real = len(self.positions)
        self.n_syn = 0 if synthetic is None else len(synthetic.y)
        self.d_emb = emb.shape[1]
        self.n_segments = art_idx.shape[1]
        self.k_max = art_idx.shape[2]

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
        weight = self.art_weight[sl]
        mask = idx >= 0
        flat = np.where(mask, idx, 0).reshape(-1)
        vec = np.asarray(self.emb[flat], dtype=np.float16).reshape(self.text_window, self.n_segments, self.k_max, self.d_emb)
        vec[~mask] = 0
        return (
            torch.from_numpy(vec),
            torch.from_numpy(mask.copy()),
            torch.from_numpy(known.astype(np.float32)),
            torch.from_numpy(weight.astype(np.float32)),
        )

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
        emb, mask, known, weight = self._text(t)
        return {
            "x_num": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "text_emb": emb,
            "text_mask": mask,
            "text_known": known,
            "text_weight": weight,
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
