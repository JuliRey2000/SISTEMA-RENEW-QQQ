"""Tests del bundle sintético (S=4 segmentos, entity_weight, D7) y de la preparación por pliegue con sample_start."""
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.synthetic import make_synthetic_bundle
from src.evaluation.purged_cv import first_index_at_or_after, purged_walk_forward
from src.features.indicators import INDICATOR_COLUMNS
from src.features.news_features import NEWS_FEATURE_COLUMNS
from src.features.pipeline import build_feature_frame, prepare_fold


def test_synthetic_bundle_is_consistent():
    bundle = make_synthetic_bundle(n_bars=300, n_articles=80, start="2021-01-04", seed=0, d_emb=16)
    assert len(bundle.ohlcv) == 300 and bundle.emb.shape == (80, 16) and bundle.emb.dtype == np.float16
    assert set(bundle.aligned["segment"]) == {"company_in", "company_off", "macro_in", "macro_off"}
    assert set(bundle.aligned["category"]) == {"company", "macro"}
    assert "entity_weight" in bundle.aligned.columns
    assert (bundle.aligned["entity_weight"] > 0).all()
    assert (bundle.aligned["ts_utc"] < bundle.aligned["ts_close"]).all()
    assert (bundle.aligned["ts_effective"] < bundle.aligned["ts_close"]).all()
    assert set(bundle.probs.columns) == {"article_id", "p_pos", "p_neg", "p_neu"}
    assert (bundle.aligned["time_known"] == 0).any()
    # Verificar regla D7 en el bundle sintético: artículos con time_known == 0 nunca caen en la sesión D
    unk = bundle.aligned[bundle.aligned["time_known"] == 0]
    pub_date_et = unk["ts_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    bar_date_et = unk["ts_close"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    assert (pub_date_et < bar_date_et).all()


def test_feature_frame_and_fold_preparation_with_sample_start():
    cfg = load_config("configs/smoke.yaml", overrides=["cv.lookback=20", "features.mrmr_k=4"])
    bundle = make_synthetic_bundle(n_bars=1500, n_articles=200, start="2021-01-04", seed=0, d_emb=16)
    frame = build_feature_frame(bundle, cfg, ffd_d=0.4)
    assert set(INDICATOR_COLUMNS) | set(NEWS_FEATURE_COLUMNS) | {"ffd_logclose"} == set(frame.features.columns)
    assert list(frame.targets.columns) == ["y1", "y65"] and len(frame.features) == 1500

    test_start = first_index_at_or_after(frame.grid["ts_close"], "2021-05-03")
    fold = purged_walk_forward(1500, test_start, n_folds=2, horizon=65, val_frac=0.1)[0]
    data = prepare_fold(frame, fold, cfg)
    always = cfg.features.always_include
    assert data.feature_names[: len(always)] == always and len(data.feature_names) == len(always) + 4
    assert data.x_scaled.shape == (1500, len(data.feature_names)) and data.y_std.shape == (1500, 2)
    assert data.train_pos.max() + 130 < data.test_pos.min() and data.val_pos.max() + 65 < data.test_pos.min()
    assert not np.isnan(data.x_scaled[data.train_pos]).any()
    assert abs(np.nanmean(data.y_std[data.train_pos].astype(np.float64), axis=0)).max() < 1e-4
    assert data.feature_names[data.ret_col] == "ret_1" and data.ret_std > 0

    # Verificar que data.sample_start filtra train_pos / val_pos / test_pos
    cfg_cut = load_config("configs/smoke.yaml", overrides=["cv.lookback=20", "features.mrmr_k=4", "data.sample_start=2021-02-15"])
    data_cut = prepare_fold(frame, fold, cfg_cut)
    min_ts = pd.Timestamp("2021-02-15", tz="America/New_York")
    assert (frame.grid["ts_close"].iloc[data_cut.train_pos] >= min_ts).all()
    assert data_cut.train_pos.min() > data.train_pos.min()
