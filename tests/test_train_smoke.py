"""Smoke end-to-end: train.py con configs/smoke.yaml crea un run de MLflow completo en CPU.

Incluye también tests unitarios de las utilidades de reanudación (fingerprint,
can_resume) y de la caché de FFD sensible a cambios de datos o configuración.
"""
import numpy as np
import mlflow

from src.config import data_paths, load_config
from src.train import can_resume, fingerprint, main, mark_done, resolve_ffd


def test_train_smoke_end_to_end(tmp_path):
    root = tmp_path / "data"
    tracking = (tmp_path / "mlruns").as_posix()
    run_id = main(["--config", "configs/smoke.yaml", f"data.root={root.as_posix()}", f"mlflow.tracking_uri={tracking}"])

    client = mlflow.MlflowClient(tracking_uri=tracking)
    run = client.get_run(run_id)
    metrics = run.data.metrics
    for key in ("cv/mean_ic_h1", "cv/mean_ic_h65", "cv/mean_mae_h1", "cv/std_mae_h65", "bt/sharpe_h1", "bt/sharpe_h65", "bt/bh_sharpe_h1"):
        assert key in metrics, key
    assert "ffd_d" in run.data.params and run.data.params["bar_label"] == "synthetic"

    children = client.search_runs([run.info.experiment_id], f"tags.mlflow.parentRunId = '{run_id}'")
    assert len(children) == 2
    child_metrics = children[0].data.metrics
    for key in ("val/huber_h1", "val/huber_h65", "test/ic_h1", "test/ic_h65", "text_gate_mean", "uw_s_h1",
                "uw_s_h65", "gan/disc_score", "test/text_gate_mean", "test/text_gate_mean_all_positions",
                "test/dropped_bars", "gan/n_eval_real_shock_bin"):
        assert key in child_metrics, key

    for k in (0, 1):
        assert (root / "artifacts" / f"fold{k}" / "model_best.pt").exists()
        assert (root / "artifacts" / f"fold{k}" / "timegan.pt").exists()
        assert (root / "artifacts" / f"fold{k}" / "mrmr_features.json").exists()
        assert (root / "artifacts" / f"fold{k}" / "model_best.pt.done").exists()
        assert (root / "artifacts" / f"fold{k}" / "timegan.pt.done").exists()
    assert (root / "artifacts" / "oos_predictions.parquet").exists()
    assert (root / "artifacts" / "ffd.json").exists()


def test_fingerprint_is_stable_and_sensitive():
    meta = {"a": 1, "b": [1, 2, 3], "c": "texto"}
    arr1 = np.arange(12, dtype=np.float32).reshape(3, 4)
    arr2 = np.array([1, 2, 3], dtype=np.int64)

    fp = fingerprint(meta, arr1, arr2)
    assert fingerprint(meta, arr1, arr2) == fp  # determinista con las mismas entradas

    arr1_otro_valor = arr1.copy()
    arr1_otro_valor[0, 0] = 99.0
    assert fingerprint(meta, arr1_otro_valor, arr2) != fp  # cambia un elemento del array

    arr1_otro_dtype = arr1.astype(np.float64)
    assert fingerprint(meta, arr1_otro_dtype, arr2) != fp  # cambia el dtype, mismos valores

    meta_otro_valor = {"a": 2, "b": [1, 2, 3], "c": "texto"}
    assert fingerprint(meta_otro_valor, arr1, arr2) != fp  # cambia un valor de meta


def test_can_resume_requires_matching_marker(tmp_path):
    artifact = tmp_path / "model_best.pt"
    fp = "huella-esperada"

    assert can_resume(artifact, fp) is False  # el artefacto no existe

    artifact.write_bytes(b"contenido binario simulado")
    assert can_resume(artifact, fp) is False  # existe pero sin marcador .done

    marker = artifact.with_name(artifact.name + ".done")
    marker.write_text("otra-huella-distinta", encoding="utf-8")
    assert can_resume(artifact, fp) is False  # el marcador guarda otra huella

    mark_done(artifact, fp)
    assert can_resume(artifact, fp) is True  # marcador reescrito con la huella correcta


def test_resolve_ffd_recomputes_when_cache_is_stale(tmp_path, monkeypatch):
    cfg = load_config("configs/smoke.yaml", [f"data.root={tmp_path.as_posix()}"])
    paths = data_paths(cfg)
    rng = np.random.default_rng(0)
    log_close = np.log(300.0) + np.cumsum(rng.normal(0.0, 0.002, 1200))

    first = resolve_ffd(log_close, 800, cfg, paths)
    assert first["train_end"] == 800

    second = resolve_ffd(log_close, 1000, cfg, paths)
    assert second["train_end"] == 1000

    def _no_debe_llamarse(*args, **kwargs):
        raise AssertionError("search_min_d no debía llamarse: la caché seguía siendo válida")

    monkeypatch.setattr("src.train.search_min_d", _no_debe_llamarse)
    third = resolve_ffd(log_close, 1000, cfg, paths)
    assert third["train_end"] == 1000
    assert third == second
