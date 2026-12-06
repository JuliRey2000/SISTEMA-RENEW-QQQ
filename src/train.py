"""Entrypoint de entrenamiento con MLflow (Sección 11 de la spec / Fase 8, S=4 segmentos).

Uso:
  python -m src.train --config configs/colab.yaml            # datos reales en Drive
  python -m src.train --config configs/smoke.yaml            # sintético, CPU, < 1 minuto
  python -m src.train --config configs/colab.yaml gan.enabled=false   # ablación sin inyección

Reanudación: `ffd.json`, `candle_mean_cls.npy`, `timegan.pt` y `model_best.pt` solo se
reutilizan si su marcador `.done` guarda la misma huella sha256 que la ejecución actual
(datos del pliegue, hiperparámetros, contenido de los embeddings y `CACHE_VERSION`). El
marcador se borra antes de reentrenar: un artefacto a medio escribir nunca queda como válido.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
import random
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.backtesting.engine import run_backtest
from src.backtesting.strategy import overlapping_exposure, threshold_signal
from src.config import Config, DataPaths, data_paths, load_config
from src.data.synthetic import DataBundle, load_real_bundle, make_synthetic_bundle
from src.evaluation.metrics import metrics_by_horizon
from src.evaluation.purged_cv import FoldSplit, first_index_at_or_after, purged_walk_forward
from src.features.dataset import (
    HybridDataset, MixedBatchSampler, SyntheticBank, build_article_index, compute_candle_mean_cls, resolve_k_by_segment,
)
from src.features.fracdiff import search_min_d
from src.features.pipeline import FeatureFrame, FoldData, build_feature_frame, prepare_fold, prepare_test_asset_fold
from src.models.hybrid import build_model, count_parameters
from src.models.losses import UncertaintyWeightedHuber
from src.models.timegan import (
    GanConfig, TimeGAN, build_conditions, build_gan_sequences, discriminative_score, sample_sequences,
    targets_from_sequences, train_timegan, vol_bin_edges, vol_bins,
)
from src.models.trainer import load_checkpoint, predict, train_one_fold
from src.visualization import plots
from src.visualization.mlflow_utils import log_dataframe, log_figure, log_json, log_params_safe

log = logging.getLogger("train")
# Se incluye en todas las huellas. Súbelo cuando cambie el código que produce los
# artefactos cacheados (modelo, GAN, features) para invalidar lo entrenado con el anterior.
CACHE_VERSION = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mlflow_metric(name: str, value: float, step: int) -> None:
    mlflow.log_metric(name, float(value), step=step)


def fingerprint(meta: dict, *arrays: np.ndarray) -> str:
    """Huella sha256 de metadatos y arrays, usada para invalidar cachés y reanudaciones."""
    hasher = hashlib.sha256()
    hasher.update(json.dumps(meta, sort_keys=True, default=str).encode("utf-8"))
    for array in arrays:
        hasher.update(str(array.dtype).encode("utf-8"))
        hasher.update(str(array.shape).encode("utf-8"))
        hasher.update(np.ascontiguousarray(array).tobytes())
    return hasher.hexdigest()


def can_resume(artifact: Path, fp: str) -> bool:
    """True solo si `artifact` y su marcador `.done` existen y este guarda exactamente `fp`."""
    marker = artifact.with_name(artifact.name + ".done")
    if not artifact.exists() or not marker.exists():
        return False
    return marker.read_text(encoding="utf-8").strip() == fp


def clear_done(artifact: Path) -> None:
    """Borra el marcador `.done` antes de regenerar `artifact`.

    El entrenamiento sobrescribe el artefacto en cada época que mejora; si se interrumpe,
    el marcador de una ejecución anterior (otra configuración) seguiría validándolo y la
    siguiente ejecución reanudaría unos pesos que no le corresponden.
    """
    artifact.with_name(artifact.name + ".done").unlink(missing_ok=True)


def emb_fingerprint(emb: np.ndarray, max_rows: int = 20_000) -> str:
    """Huella del contenido de los embeddings (muestra uniforme de filas más la forma).

    La forma sola no basta: regenerar los embeddings con otro texto, modelo o `max_tokens`
    conserva `(n, d)` y antes se reutilizaban `candle_mean_cls.npy`, el GAN y el modelo.
    """
    n = int(emb.shape[0])
    rows = np.unique(np.linspace(0, max(n - 1, 0), num=min(n, max_rows), dtype=np.int64)) if n else np.zeros(0, dtype=np.int64)
    return fingerprint({"shape": list(emb.shape)}, np.asarray(emb[rows]))


def mark_done(artifact: Path, fp: str) -> None:
    """Escribe la huella `fp` en el marcador `.done`. Llamar solo tras completar el artefacto."""
    artifact.with_name(artifact.name + ".done").write_text(fp, encoding="utf-8")


def _resumable(label: str, artifact: Path, fp: str) -> bool:
    """Evalúa `can_resume` y, si el artefacto existe pero no se puede reanudar, registra el motivo."""
    ok = can_resume(artifact, fp)
    if artifact.exists() and not ok:
        marker = artifact.with_name(artifact.name + ".done")
        reason = "sin marcador .done" if not marker.exists() else "huella distinta a la registrada"
        log.info("%s: no se puede reanudar %s (%s); se recalculará", label, artifact, reason)
    return ok


def load_bundle(cfg: Config) -> DataBundle:
    if cfg.data.synthetic:
        return make_synthetic_bundle(cfg.data.synthetic_n_bars, cfg.data.synthetic_n_articles, cfg.data.synthetic_start, seed=cfg.train.seed, d_emb=cfg.model.d_emb)
    return load_real_bundle(
        data_paths(cfg),
        cfg.data.get("emb_local_cache"),
        train_symbol=str(cfg.data.symbol),
        test_symbol=cfg.data.get("test_symbol"),
    )


def resolve_ffd(log_close: np.ndarray, train_end: int, cfg: Config, paths: DataPaths) -> dict:
    """d de FFD estimado sobre el entrenamiento del pliegue 1 y cacheado en artifacts/ffd.json."""
    current = {
        "train_end": int(train_end),
        "d_step": cfg.features.ffd_d_step,
        "tau": cfg.features.ffd_tau,
        "pvalue_threshold": cfg.features.ffd_pvalue,
        "data_sha256": fingerprint({}, log_close[:train_end]),
    }
    if paths.ffd_json.exists():
        cached = json.loads(paths.ffd_json.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in current.items()):
            return cached
        log.info("ffd.json: caché obsoleta (train_end, parámetros de FFD o datos distintos); se recalcula d")
    result = search_min_d(log_close[:train_end], d_step=cfg.features.ffd_d_step, tau=cfg.features.ffd_tau, pvalue_threshold=cfg.features.ffd_pvalue)
    info = {**current, "d": result.d, "pvalue": result.pvalue, "corr": result.corr, "table": result.table.to_dict(orient="list")}
    paths.ffd_json.parent.mkdir(parents=True, exist_ok=True)
    paths.ffd_json.write_text(json.dumps(info), encoding="utf-8")
    return info


def build_synthetic_bank(k: int, fold: FoldSplit, fold_data: FoldData, frame: FeatureFrame, cfg: Config, paths: DataPaths, mean_cls: np.ndarray, device: str) -> SyntheticBank | None:
    L, H = cfg.cv.lookback, cfg.cv.horizon_long
    anchors = fold_data.train_pos[fold_data.train_pos + H < fold.train_end]
    if len(anchors) < 8:
        log.warning("Pliegue %d: anclas insuficientes para el GAN (%d); sin inyección", k, len(anchors))
        return None
    rng = np.random.default_rng(cfg.train.seed + k)
    if len(anchors) > cfg.gan.max_train_sequences:
        anchors = np.sort(rng.choice(anchors, cfg.gan.max_train_sequences, replace=False))
    X = build_gan_sequences(fold_data.x_scaled, anchors, L, H)
    ok = ~np.isnan(X).any(axis=(1, 2))
    X, anchors = X[ok], anchors[ok]

    vol_all = frame.features["rvol_65"].to_numpy(dtype=float)
    edges = vol_bin_edges(vol_all[anchors], cfg.gan.n_vol_bins)
    bins = vol_bins(vol_all, edges)
    C = build_conditions(mean_cls, anchors, bins, cfg.gan.n_vol_bins)
    n_segments = int(mean_cls.shape[1])

    gan_keys = (
        "d_z", "hidden", "d_noise", "d_cond_proj", "n_vol_bins", "n_critic", "lambda_gp",
        "eta_supervised", "eta_moment", "epochs_ae", "epochs_sup", "epochs_joint", "batch_size", "lr",
    )
    fp = fingerprint(
        {
            "gan": {key: getattr(cfg.gan, key) for key in gan_keys}, "S": n_segments, "lookback": L, "horizon": H,
            "seed": cfg.train.seed + k, "cache_version": CACHE_VERSION,
        },
        X, C,
    )

    model = TimeGAN(
        n_features=X.shape[2],
        d_emb=cfg.model.d_emb,
        n_vol_bins=cfg.gan.n_vol_bins,
        d_cond_proj=cfg.gan.d_cond_proj,
        d_z=cfg.gan.d_z,
        hidden=cfg.gan.hidden,
        d_noise=cfg.gan.d_noise,
        n_segments=n_segments,
    )
    ckpt = paths.fold_dir(k) / "timegan.pt"
    if cfg.gan.resume and _resumable(f"Pliegue {k}: GAN", ckpt, fp):
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.to(device)
        mlflow.set_tag("gan_resumed", "true")
    else:
        clear_done(ckpt)
        train_timegan(model, X, C, GanConfig.from_config(cfg.gan), device=device, log_fn=_mlflow_metric, seed=cfg.train.seed + k)
        torch.save(model.state_dict(), ckpt)
        mark_done(ckpt, fp)

    shock_rows = np.flatnonzero(bins[anchors] == cfg.gan.shock_bin)
    shock_fallback = len(shock_rows) == 0
    if shock_fallback:
        shock_rows = np.arange(len(anchors))
    shock = anchors[shock_rows]
    chosen = rng.choice(shock, cfg.gan.n_synthetic, replace=True)
    C_shock = build_conditions(mean_cls, chosen, bins, cfg.gan.n_vol_bins, force_bin=cfg.gan.shock_bin)
    seq = sample_sequences(model, C_shock, L + H, device=device, seed=cfg.train.seed + k)
    y_raw = targets_from_sequences(seq, fold_data.ret_col, fold_data.ret_mean, fold_data.ret_std, L, H)
    y_std = fold_data.target_scaler.transform(y_raw).astype(np.float32)

    n_eval = min(len(shock_rows), len(seq), 512)
    eval_rows = np.sort(rng.choice(shock_rows, n_eval, replace=False))
    real_eval, synth_eval = X[eval_rows], seq[:n_eval]
    if shock_fallback:
        log.warning("Pliegue %d: decil de shock %d vacío; el score discriminativo usa %d ventanas reales de todos los anclajes (respaldo)", k, cfg.gan.shock_bin, n_eval)
    else:
        log.info("Pliegue %d: score discriminativo sobre %d ventanas reales del decil %d (de %d disponibles)", k, n_eval, cfg.gan.shock_bin, len(shock_rows))
    disc = discriminative_score(real_eval, synth_eval, epochs=cfg.gan.disc_epochs, device=device)
    mlflow.log_metric("gan/disc_score", disc)
    mlflow.log_metric("gan/n_train_sequences", float(len(X)))
    mlflow.log_metric("gan/n_eval_real_shock_bin", float(n_eval))
    mlflow.log_metric("gan/eval_shock_bin_fallback", float(shock_fallback))
    log_figure(plots.plot_gan_pca(real_eval, synth_eval), "figures/gan_pca.png")
    log_figure(plots.plot_gan_paths(X, seq, fold_data.ret_col), "figures/gan_paths.png")
    return SyntheticBank(x_num=seq[:, :L].astype(np.float32), y=y_std, anchor_pos=chosen.astype(np.int64))


def run_fold(
    k: int,
    fold: FoldSplit,
    frame: FeatureFrame,
    cfg: Config,
    paths: DataPaths,
    art_idx,
    art_known,
    emb,
    mean_cls,
    device: str,
    bundle: DataBundle | None = None,
    ffd_d: float | None = None,
    art_weight: np.ndarray | None = None,
    emb_fp: str = "",
) -> dict:
    fold_dir = paths.fold_dir(k)
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_data = prepare_fold(frame, fold, cfg)
    if cfg.data.get("test_symbol") and bundle is not None and bundle.test_ohlcv is not None:
        x_test_scaled, y_test_std, test_pos = prepare_test_asset_fold(
            frame, bundle.test_ohlcv, bundle, fold, fold_data, cfg, ffd_d=ffd_d
        )
    else:
        x_test_scaled, y_test_std, test_pos = fold_data.x_scaled, fold_data.y_std, fold_data.test_pos

    ts = frame.grid["ts_close"]
    log_params_safe({
        "fold": k,
        "train_symbol": bundle.train_symbol if bundle is not None else str(cfg.data.symbol),
        "test_symbol": bundle.test_symbol if bundle is not None else str(cfg.data.get("test_symbol") or cfg.data.symbol),
        "train_start": ts.iloc[fold_data.train_pos[0]], "train_end": ts.iloc[fold_data.train_pos[-1]],
        "val_start": ts.iloc[fold_data.val_pos[0]], "val_end": ts.iloc[fold_data.val_pos[-1]],
        "test_start": ts.iloc[test_pos[0]], "test_end": ts.iloc[test_pos[-1]],
        "n_train": len(fold_data.train_pos), "n_val": len(fold_data.val_pos), "n_test": len(test_pos),
        "n_features": len(fold_data.feature_names), "features": ",".join(fold_data.feature_names),
    })
    dropped_bars = len(fold.test_idx) - len(test_pos)
    if dropped_bars:
        log.warning("Pliegue %d: %d de %d barras de test descartadas por ventana incompleta o target NaN; "
                    "las barras restantes no son contiguas en el backtest", k, dropped_bars, len(fold.test_idx))
    else:
        log.info("Pliegue %d: ninguna de las %d barras de test descartada", k, len(fold.test_idx))
    mlflow.log_metric("test/dropped_bars", float(dropped_bars))
    (fold_dir / "mrmr_features.json").write_text(json.dumps(fold_data.feature_names), encoding="utf-8")
    fold_data.target_scaler.save(fold_dir / "target_scaler.json")
    with open(fold_dir / "feature_scaler.pkl", "wb") as fh:
        pickle.dump(fold_data.feature_scaler, fh)

    bank = build_synthetic_bank(k, fold, fold_data, frame, cfg, paths, mean_cls, device) if cfg.gan.enabled else None
    L, M = cfg.cv.lookback, cfg.news.text_window
    n_segments = int(art_idx.shape[1])
    weight_arr = np.ones_like(art_known, dtype=np.float32) if art_weight is None else art_weight

    def make_dataset(positions, synthetic=None, x_arr=None, y_arr=None):
        x_use = fold_data.x_scaled if x_arr is None else x_arr
        y_use = fold_data.y_std if y_arr is None else y_arr
        return HybridDataset(x_use, y_use, positions, art_idx, art_known, emb, L, M, synthetic=synthetic, art_weight=weight_arr)

    n_syn = 0 if bank is None else len(bank.y)
    sampler = MixedBatchSampler(len(fold_data.train_pos), n_syn, cfg.train.batch_size, cfg.gan.rho, seed=cfg.train.seed + k)
    workers = int(cfg.train.num_workers)
    pin = device.startswith("cuda")
    loader_kwargs = {"num_workers": workers, "pin_memory": pin}
    if workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_loader = DataLoader(make_dataset(fold_data.train_pos, bank), batch_sampler=sampler, **loader_kwargs)
    val_loader = DataLoader(make_dataset(fold_data.val_pos), batch_size=cfg.train.batch_size * 2, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(make_dataset(test_pos, x_arr=x_test_scaled, y_arr=y_test_std), batch_size=cfg.train.batch_size * 2, shuffle=False, **loader_kwargs)

    last = int(fold_data.val_pos[-1]) + 1
    k_by_seg = resolve_k_by_segment(cfg.news)
    meta = {
        "model": cfg.model.to_dict(),
        "train": {key: value for key, value in cfg.train.to_dict().items() if key not in ("resume", "num_workers")},
        "loss": cfg.loss.to_dict(),
        "text_window": M,
        "lookback": L,
        "rho": cfg.gan.rho,
        "S": n_segments,
        "text_mode": cfg.news.get("text_mode", "title"),
        "switchover_date": cfg.news.get("switchover_date", "2024-01-01"),
        "news_k": k_by_seg,
        "features": fold_data.feature_names,
        "emb_shape": list(emb.shape),
        "emb_fp": emb_fp,
        "cache_version": CACHE_VERSION,
    }
    if not cfg.news.get("enabled", True):
        # Solo se añade al desactivar: así las huellas de los modelos con noticias no cambian.
        meta["news_enabled"] = False
    arrays = [
        fold_data.train_pos,
        fold_data.val_pos,
        fold_data.x_scaled[:last],
        fold_data.y_std[:last],
        art_idx[:last],
        art_known[:last],
        weight_arr[:last],
    ]
    if bank is not None:
        arrays += [bank.x_num, bank.y, bank.anchor_pos]
    fp = fingerprint(meta, *arrays)

    # La inicialización depende solo de `train.seed + k`: sin esto variaba según se hubiera
    # reanudado o no el GAN (que consume y vuelve a fijar el generador global).
    set_seed(cfg.train.seed + k)
    model = build_model(cfg, n_vars=len(fold_data.feature_names), n_segments=n_segments).to(device)
    criterion = UncertaintyWeightedHuber(2, tuple(cfg.loss.base_weights), cfg.loss.delta, cfg.loss.lambda_syn).to(device)
    mlflow.log_param("n_parameters", count_parameters(model))
    ckpt = fold_dir / "model_best.pt"
    if cfg.train.resume and _resumable(f"Pliegue {k}: modelo", ckpt, fp):
        info = load_checkpoint(model, criterion, ckpt, device)
        mlflow.set_tag("resumed", "true")
        log.info("Pliegue %d: checkpoint reanudado (época %d, val %.4f)", k, info["epoch"], info["val_score"])
    else:
        clear_done(ckpt)
        train_one_fold(model, criterion, train_loader, val_loader, sampler, cfg.train, device, ckpt, _mlflow_metric, fold_data.target_scaler)
        mark_done(ckpt, fp)

    use_amp = bool(cfg.train.amp) and device.startswith("cuda")
    test = predict(model, test_loader, device, use_amp)
    y_raw = fold_data.target_scaler.inverse(test["y"])
    pred_raw = fold_data.target_scaler.inverse(test["pred"])
    metrics = metrics_by_horizon(y_raw, pred_raw)
    for name, value in metrics.items():
        if np.isfinite(value):
            mlflow.log_metric(f"test/{name}", float(value))
    mlflow.log_metric("test/text_gate_mean", float(test["gate"].mean()))
    mlflow.log_metric("test/text_gate_mean_all_positions", float(test["gate_all_positions"]))

    oos = pd.DataFrame({
        "fold": k,
        "ts_close": ts.iloc[test_pos].reset_index(drop=True),
        "y1": y_raw[:, 0], "y65": y_raw[:, 1], "pred_h1": pred_raw[:, 0], "pred_h65": pred_raw[:, 1],
        "gate": test["gate"],
        "sigma_h1": float(fold_data.target_scaler.std[0]), "sigma_h65": float(fold_data.target_scaler.std[1]),
    })
    oos.to_parquet(fold_dir / "oos_predictions.parquet", index=False)
    log_figure(plots.plot_vsn_importance(fold_data.feature_names, test["vsn"]), "figures/vsn_importance.png")
    log_figure(plots.plot_gate_over_time(test["gate"], f"compuerta de texto en test, pliegue {k}"), "figures/gate_test.png")
    for j, h in enumerate(("h1", "h65")):
        log_figure(plots.plot_pred_vs_real(y_raw[:, j], pred_raw[:, j], f"{h}, pliegue {k}"), f"figures/pred_vs_real_{h}.png")
    mlflow.log_artifacts(str(fold_dir), artifact_path="fold_artifacts")
    return {"metrics": metrics, "oos": oos}


def run_backtests(oos: pd.DataFrame, cfg: Config, horizon: int) -> None:
    ret_next = oos["y1"].to_numpy(dtype=float)
    tau, cost, bpy = cfg.backtest.tau, cfg.backtest.cost_bps, cfg.backtest.bars_per_year
    pos_h1 = threshold_signal((oos["pred_h1"] / oos["sigma_h1"]).to_numpy(), 1.0, tau)
    signal_h65 = threshold_signal((oos["pred_h65"] / oos["sigma_h65"]).to_numpy(), 1.0, tau)
    pos_h65 = overlapping_exposure(signal_h65, horizon)
    bh = np.exp(np.cumsum(ret_next))
    for name, position in (("h1", pos_h1), ("h65", pos_h65)):
        result = run_backtest(ret_next, position, cost_bps=cost, bars_per_year=bpy)
        for metric, value in result.metrics.items():
            if np.isfinite(value):
                mlflow.log_metric(f"bt/{metric}_{name}", float(value))
        log_figure(plots.plot_equity(result.equity, bh, f"estrategia {name} vs comprar y mantener"), f"figures/equity_{name}.png")


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Entrena el sistema híbrido con validación purgada y MLflow")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*", help="clave=valor, p. ej. gan.enabled=false")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    set_seed(cfg.train.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=cfg.mlflow.run_name) as parent:
        log_params_safe(cfg.to_flat_dict())
        mlflow.set_tag("device", device)
        bundle = load_bundle(cfg)
        mlflow.log_param("bar_label", bundle.bar_label)

        frame0 = build_feature_frame(bundle, cfg, ffd_d=None)
        n_bars, H = len(frame0.features), cfg.cv.horizon_long
        test_start = first_index_at_or_after(frame0.grid["ts_close"], cfg.cv.test_start)
        folds = purged_walk_forward(n_bars, test_start, cfg.cv.n_folds, H, cfg.cv.val_frac)

        ffd = resolve_ffd(frame0.log_close, folds[0].train_end, cfg, paths)
        mlflow.log_params({"ffd_d": ffd["d"], "ffd_adf_pvalue": ffd["pvalue"], "ffd_corr_with_original": ffd["corr"]})
        log_figure(plots.plot_ffd_search(pd.DataFrame(ffd["table"]), ffd["d"], cfg.features.ffd_pvalue), "figures/ffd_search.png")
        frame = build_feature_frame(bundle, cfg, ffd_d=ffd["d"])

        art_idx, art_known, art_weight = build_article_index(bundle.aligned, frame.grid["ts_close"], cfg.news)
        emb_fp = emb_fingerprint(bundle.emb)
        n_aligned = len(bundle.aligned)
        if n_aligned:
            n_indexed = int((art_idx >= 0).sum())
            mlflow.log_metric("data/articles_aligned", float(n_aligned))
            mlflow.log_metric("data/articles_in_text_index", float(n_indexed))
            log.info(
                "Rama de texto: %d de %d artículos alineados entran en el top-k por vela (%.1f %%)",
                n_indexed, n_aligned, 100.0 * n_indexed / n_aligned,
            )
        mean_cls_path = paths.features_dir / "candle_mean_cls.npy"
        if cfg.data.synthetic:
            mean_cls = compute_candle_mean_cls(art_idx, bundle.emb)
        else:
            mean_cls_fp = fingerprint(
                {
                    "news_k": resolve_k_by_segment(cfg.news),
                    "S": int(art_idx.shape[1]),
                    "text_mode": cfg.news.get("text_mode", "title"),
                    "switchover_date": cfg.news.get("switchover_date", "2024-01-01"),
                    "emb_shape": list(bundle.emb.shape),
                    "emb_fp": emb_fp,
                    "cache_version": CACHE_VERSION,
                },
                art_idx,
            )
            if _resumable("candle_mean_cls", mean_cls_path, mean_cls_fp):
                mean_cls = np.load(mean_cls_path)
            else:
                clear_done(mean_cls_path)
                mean_cls = compute_candle_mean_cls(art_idx, bundle.emb)
                mean_cls_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(mean_cls_path, mean_cls)
                mark_done(mean_cls_path, mean_cls_fp)

        fold_results = []
        for fold in folds:
            with mlflow.start_run(run_name=f"fold_{fold.fold}", nested=True):
                fold_results.append(
                    run_fold(
                        fold.fold, fold, frame, cfg, paths, art_idx, art_known,
                        bundle.emb, mean_cls, device, bundle=bundle, ffd_d=ffd["d"],
                        art_weight=art_weight, emb_fp=emb_fp,
                    )
                )

        for name in fold_results[0]["metrics"]:
            values = np.array([r["metrics"][name] for r in fold_results], dtype=float)
            if np.isfinite(values).any():
                mlflow.log_metric(f"cv/mean_{name}", float(np.nanmean(values)))
                mlflow.log_metric(f"cv/std_{name}", float(np.nanstd(values)))
        oos = pd.concat([r["oos"] for r in fold_results], ignore_index=True).sort_values("ts_close").reset_index(drop=True)
        oos.to_parquet(paths.artifacts_dir / "oos_predictions.parquet", index=False)
        log_dataframe(oos, "oos_predictions.csv")
        run_backtests(oos, cfg, H)
        log_json([{"fold": f.fold, "train_end": f.train_end, "test_start": int(f.test_idx[0]), "test_end": int(f.test_idx[-1])} for f in folds], "folds.json")
        log.info("Run %s completado", parent.info.run_id)
        return parent.info.run_id


if __name__ == "__main__":
    main()
