"""Tests de carga de configuración y overrides."""
from pathlib import Path

from src.config import Config, data_paths, load_config


def test_default_config_loads_and_exposes_attributes():
    cfg = load_config("configs/default.yaml")
    assert cfg.model.d_model == 64
    assert cfg.cv.horizon_long == 65
    assert cfg["train"]["batch_size"] == 32


def test_partial_yaml_overrides_default():
    cfg = load_config("configs/smoke.yaml")
    assert cfg.data.synthetic is True
    assert cfg.model.d_model == 8
    # claves no tocadas por smoke conservan el valor por defecto
    assert cfg.features.ffd_tau == 1.0e-4


def test_cli_overrides_are_typed():
    cfg = load_config("configs/default.yaml", overrides=["model.d_model=16", "train.amp=false", "data.root=/tmp/x"])
    assert cfg.model.d_model == 16
    assert cfg.train.amp is False
    assert cfg.data.root == "/tmp/x"


def test_flat_dict_has_dotted_keys():
    cfg = load_config("configs/default.yaml")
    flat = cfg.to_flat_dict()
    assert flat["model.d_model"] == 64
    assert flat["loss.base_weights"] == "[1.0, 1.0]"


def test_data_paths_are_under_root(tmp_path):
    cfg = load_config("configs/default.yaml", overrides=[f"data.root={tmp_path.as_posix()}"])
    p = data_paths(cfg)
    assert p.root == Path(tmp_path)
    assert p.processed_ohlcv == Path(tmp_path) / "processed" / "qqq_30min.parquet"
    assert p.fold_dir(3) == Path(tmp_path) / "artifacts" / "fold3"
    assert isinstance(cfg, Config)
