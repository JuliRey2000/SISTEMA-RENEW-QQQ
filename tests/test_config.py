"""Tests de carga de configuración y overrides."""
from pathlib import Path

import pytest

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
    assert p.processed_ohlcv_for("qqq") == Path(tmp_path) / "processed" / "qqq_30min.parquet"
    assert p.raw_1m_dir("qqq") == Path(tmp_path) / "raw" / "qqq_1m"
    assert p.raw_30m_dir("qqq") == Path(tmp_path) / "raw" / "qqq_30min"
    assert p.raw_av_dir("QQQ", "1min") == Path(tmp_path) / "raw" / "av" / "qqq_1min"
    assert p.raw_av_dir("qqq", "30min") == Path(tmp_path) / "raw" / "av" / "qqq_30min"
    assert p.raw_av_news_dir == Path(tmp_path) / "raw" / "av_news"
    assert p.raw_nyt_dir == Path(tmp_path) / "raw" / "nyt"
    assert p.raw_fomc_dir == Path(tmp_path) / "raw" / "fomc"
    assert p.raw_sec_dir == Path(tmp_path) / "raw" / "sec"
    assert p.raw_fred_dir == Path(tmp_path) / "raw" / "fred"
    assert p.news_company == Path(tmp_path) / "processed" / "news_company.parquet"
    assert p.news_macro == Path(tmp_path) / "processed" / "news_macro.parquet"
    assert p.news_all == Path(tmp_path) / "processed" / "news_all.parquet"
    assert p.news_av == Path(tmp_path) / "processed" / "news_av.parquet"
    assert p.news_overlap == Path(tmp_path) / "processed" / "news_overlap.parquet"
    assert p.emb_overlap_dir == Path(tmp_path) / "embeddings_overlap"
    assert p.events == Path(tmp_path) / "processed" / "events.parquet"
    assert p.ndx_weights == Path(tmp_path) / "processed" / "ndx_weights_monthly.parquet"
    assert p.news_universe == Path(tmp_path) / "processed" / "news_universe.json"
    assert p.fold_dir(3) == Path(tmp_path) / "artifacts" / "fold3"
    assert isinstance(cfg, Config)


def test_phase0_default_and_smoke_config_keys():
    cfg = load_config("configs/default.yaml")
    assert cfg.data.provider == "alphavantage"
    assert cfg.data.symbol == "QQQ"
    assert cfg.data.test_symbol is None
    assert cfg.data.start == "2014-01-01"
    assert cfg.data.sample_start == "2015-01-01"
    assert cfg.data.end == "2025-12-31"
    assert cfg.data.interval == "30min"
    assert cfg.data.intraday_intervals == ["1min", "30min"]
    assert cfg.news.text_mode == "title"
    assert cfg.news.switchover_date == "2023-12-11"
    assert cfg.news.enabled is True
    assert cfg.news.overlap_start == "2022-03-01"
    assert cfg.news.categories == ["company", "macro"]
    assert cfg.news.k_company_in == 8
    assert cfg.news.k_company_off == 32
    assert cfg.news.k_macro_in == 4
    assert cfg.news.k_macro_off == 16
    assert cfg.news.fnspid.start == "2014-12-01"
    assert cfg.news.fnspid.end == "2023-12-10"
    assert cfg.news.nyt.intraday_time is False
    assert cfg.news.av.start == "2022-03-01"
    assert cfg.news.av.end == "2025-12-31"
    assert cfg.news.av.relevance_min == 0.25
    assert cfg.news.av.requests_per_min == 75
    assert "economy_monetary" in cfg.news.av.topics
    assert cfg.news.nyt.start == "2014-12-01"
    assert cfg.news.nyt.end == "2025-12-31"
    assert "Business" in cfg.news.nyt.news_desks
    assert "inflation" in cfg.news.nyt.macro_keywords
    assert cfg.news.universe_top_n == 20
    assert cfg.cv.n_folds == 7
    assert cfg.cv.test_start == "2019-01-01"

    smoke = load_config("configs/smoke.yaml")
    assert smoke.news.k_company_in <= 4
    assert smoke.news.k_company_off <= 8
    assert smoke.news.k_macro_in <= 4
    assert smoke.news.k_macro_off <= 8

    env_example = Path(".env.example").read_text(encoding="utf-8")
    for key in ("ALPHAVANTAGE_API_KEY", "NYT_API_KEY", "FRED_API_KEY", "SEC_USER_AGENT"):
        assert key in env_example, f"Falta {key} en .env.example"


def test_override_que_desciende_sobre_un_escalar_nombra_la_clave():
    # R42: antes daba un TypeError críptico al asignar sobre un int
    with pytest.raises(ValueError, match="model.d_model"):
        load_config("configs/default.yaml", overrides=["model.d_model.foo=1"])
    with pytest.raises(ValueError, match="no se puede descender a 'bar'"):
        load_config("configs/default.yaml", overrides=["cv.test_start.bar.baz=1"])
    # descender creando secciones nuevas sigue funcionando
    cfg = load_config("configs/default.yaml", overrides=["extra.seccion.clave=7"])
    assert cfg.extra.seccion.clave == 7
