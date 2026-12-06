"""Smoke end-to-end: train.py con configs/smoke.yaml crea un run de MLflow completo en CPU.

Incluye también tests unitarios de las utilidades de reanudación (fingerprint,
can_resume), la caché de FFD sensible a cambios de datos o configuración, y dos
tests extremo a extremo que llaman a `main()` dos veces sobre la misma raíz para
comprobar el cableado real de la reanudación en caliente.
"""
import json
from pathlib import Path

import numpy as np
import mlflow

from src.config import data_paths, load_config
from src.train import can_resume, fingerprint, main, mark_done, resolve_ffd


def _smoke_args(root: Path, tracking: str, *extra: str) -> list[str]:
    return ["--config", "configs/smoke.yaml", f"data.root={root.as_posix()}", f"mlflow.tracking_uri={tracking}", *extra]


def _artifact_mtimes(root: Path) -> dict[str, int]:
    """mtime de los marcadores .done y de los checkpoints: cambian solo si se recalculan."""
    paths = sorted(root.glob("artifacts/**/*.done")) + sorted(root.glob("artifacts/**/*.pt"))
    assert paths, "no se generó ningún checkpoint ni marcador"
    return {p.relative_to(root).as_posix(): p.stat().st_mtime_ns for p in paths}


def _child_runs(tracking: str, run_id: str):
    client = mlflow.MlflowClient(tracking_uri=tracking)
    experiment_id = client.get_run(run_id).info.experiment_id
    return client.search_runs([experiment_id], f"tags.mlflow.parentRunId = '{run_id}'")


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


def test_segunda_llamada_a_main_sobre_la_misma_raiz_reanuda(tmp_path):
    """R31: el cableado real de run_fold y build_synthetic_bank reutiliza los artefactos.

    La huella tiene que ser reproducible entre procesos: si no lo fuera, la segunda
    llamada reentrenaría y reescribiría los marcadores.
    """
    root = tmp_path / "data"
    tracking = (tmp_path / "mlruns").as_posix()
    args = _smoke_args(root, tracking)

    main(args)
    antes = _artifact_mtimes(root)
    assert len(antes) == 8  # 2 pliegues x (model_best.pt, timegan.pt) x (artefacto + .done)

    run_id = main(args)
    assert _artifact_mtimes(root) == antes  # nada se reescribió: se reutilizó todo

    children = _child_runs(tracking, run_id)
    assert len(children) == 2
    for child in children:
        assert child.data.tags.get("resumed") == "true", "el pliegue debería haber reanudado el modelo"
        assert child.data.tags.get("gan_resumed") == "true", "el pliegue debería haber reanudado el GAN"


def test_cambiar_cv_test_start_reentrena_y_reescribe_los_marcadores(tmp_path):
    """R31/R21: mover el corte temporal invalida la huella, así que nada rancio se reutiliza.

    Es el test que demuestra que la reanudación no puede colar un modelo entrenado sobre
    filas que con el nuevo corte pertenecen al test.
    """
    root = tmp_path / "data"
    tracking = (tmp_path / "mlruns").as_posix()

    main(_smoke_args(root, tracking))
    antes = _artifact_mtimes(root)
    ffd_antes = json.loads((root / "artifacts" / "ffd.json").read_text(encoding="utf-8"))

    run_id = main(_smoke_args(root, tracking, "cv.test_start='2021-10-01'"))
    despues = _artifact_mtimes(root)

    assert set(despues) == set(antes)
    sin_reescribir = sorted(name for name in antes if despues[name] == antes[name])
    assert not sin_reescribir, f"se reutilizaron artefactos con otro corte temporal: {sin_reescribir}"

    children = _child_runs(tracking, run_id)
    assert len(children) == 2
    for child in children:
        assert child.data.tags.get("resumed") is None, "no debería haber reanudado el modelo con otro corte"
        assert child.data.tags.get("gan_resumed") is None, "no debería haber reanudado el GAN con otro corte"

    ffd_despues = json.loads((root / "artifacts" / "ffd.json").read_text(encoding="utf-8"))
    assert ffd_despues["train_end"] != ffd_antes["train_end"]  # d de FFD recalculado sobre el nuevo tramo


def test_done_marker_is_cleared_before_retraining_and_embeddings_content_is_fingerprinted(tmp_path):
    """Un checkpoint a medio escribir no puede quedar validado por el marcador de otra ejecución."""
    import numpy as np

    from src.train import can_resume, clear_done, emb_fingerprint, mark_done

    ckpt = tmp_path / "model_best.pt"
    ckpt.write_bytes(b"pesos de la ejecucion A")
    mark_done(ckpt, "huella-A")
    assert can_resume(ckpt, "huella-A")

    # Empieza la ejecución B (otra configuración) y sobrescribe el checkpoint...
    clear_done(ckpt)
    ckpt.write_bytes(b"pesos parciales de la ejecucion B")
    # ...y se interrumpe antes de mark_done: ni A ni B pueden reanudar esos pesos
    assert not can_resume(ckpt, "huella-A") and not can_resume(ckpt, "huella-B")
    clear_done(tmp_path / "no_existe.pt")  # idempotente

    # Misma forma, contenido distinto (embeddings regenerados con otro texto o modelo)
    rng = np.random.default_rng(0)
    emb_a = rng.normal(size=(500, 8)).astype(np.float16)
    emb_b = emb_a.copy()
    emb_b[250] += 1
    assert emb_fingerprint(emb_a) == emb_fingerprint(emb_a.copy())
    assert emb_fingerprint(emb_a) != emb_fingerprint(emb_b)
    assert emb_fingerprint(np.zeros((0, 8), dtype=np.float16)) != emb_fingerprint(emb_a)


def test_news_enabled_false_entrena_sin_noticias_y_no_reutiliza_el_modelo_con_noticias(tmp_path):
    from src.features.news_features import NEWS_FEATURE_COLUMNS

    root = tmp_path / "data"
    tracking = (tmp_path / "mlruns").as_posix()
    main(_smoke_args(root, tracking, "gan.enabled=false"))
    antes = _artifact_mtimes(root)

    run_id = main(_smoke_args(root, tracking, "gan.enabled=false", "news.enabled=false"))
    despues = _artifact_mtimes(root)
    assert all(despues[name] > antes[name] for name in antes), "se reutilizó un modelo entrenado con noticias"

    for k in (0, 1):
        features = json.loads((root / "artifacts" / f"fold{k}" / "mrmr_features.json").read_text(encoding="utf-8"))
        assert not set(features) & set(NEWS_FEATURE_COLUMNS)
    for child in _child_runs(tracking, run_id):
        assert child.data.metrics["test/text_gate_mean"] == 0.0
    assert mlflow.MlflowClient(tracking_uri=tracking).get_run(run_id).data.params["news.enabled"] == "False"
