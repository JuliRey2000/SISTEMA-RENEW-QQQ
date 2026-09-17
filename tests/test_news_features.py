"""Tests de las 8 features escalares de noticias, separadas in/off."""
import pandas as pd
import pytest

from src.features.news_features import NEWS_FEATURE_COLUMNS, compute_news_features


def test_news_features_separate_in_and_off(grid_2021q1):
    grid = grid_2021q1.head(13)
    ts = grid["ts_close"]
    aligned = pd.DataFrame({
        "article_id": [0, 1, 2],
        "ts_utc": pd.to_datetime(["2021-01-04 09:00", "2021-01-04 15:10", "2021-01-04 15:20"], utc=True),
        "ts_close": [ts.iloc[0], ts.iloc[1], ts.iloc[1]],
        "segment": ["off", "in", "in"],
        "time_known": [1, 1, 0],
    })
    probs = pd.DataFrame({"article_id": [0, 1, 2], "p_pos": [0.5, 0.7, 0.1], "p_neg": [0.2, 0.2, 0.2], "p_neu": [0.3, 0.1, 0.7]})
    out = compute_news_features(aligned, probs, ts, halflife=13)
    assert list(out.columns) == NEWS_FEATURE_COLUMNS
    assert len(out) == 13 and list(out.index) == list(range(13))
    assert out.loc[1, "n_in"] == 2 and out.loc[1, "n_off"] == 0
    assert abs(out.loc[1, "sent_mean_in"] - 0.2) < 1e-9  # media de (0.5, -0.1)
    assert out.loc[1, "known_frac_in"] == 0.5
    assert out.loc[0, "n_off"] == 1 and abs(out.loc[0, "sent_mean_off"] - 0.3) < 1e-9
    assert abs(out.loc[0, "sent_ewm_off"] - 0.3) < 1e-9  # primer valor de la EWM
    assert 0.0 < out.loc[1, "sent_ewm_off"] < 0.3  # decae con vela vacía
    assert (out.loc[2:, "n_in"] == 0).all()


def _aligned_y_probs(n: int, ts):
    aligned = pd.DataFrame({
        "article_id": list(range(n)),
        "ts_utc": pd.to_datetime(["2021-01-04 15:10"] * n, utc=True),
        "ts_close": [ts.iloc[1]] * n,
        "segment": ["in"] * n,
        "time_known": [1] * n,
    })
    probs = pd.DataFrame({"article_id": list(range(n)), "p_pos": [0.5] * n, "p_neg": [0.2] * n, "p_neu": [0.3] * n})
    return aligned, probs


def test_lanza_si_probs_no_cubre_los_articulos_alineados(grid_2021q1):
    # R32: un probs.parquet corto haría desaparecer artículos de n_in/sent_mean_* en silencio
    # mientras siguen alimentando la rama de texto por art_idx.
    ts = grid_2021q1.head(13)["ts_close"]
    aligned, probs = _aligned_y_probs(200, ts)
    with pytest.raises(ValueError, match="Cobertura de probs insuficiente"):
        compute_news_features(aligned, probs.iloc[:190], ts, halflife=13)
    # 199 de 200 = 0.995 >= 0.99: pasa
    out = compute_news_features(aligned, probs.iloc[:199], ts, halflife=13)
    assert out.loc[1, "n_in"] == 199


def test_lanza_si_probs_trae_article_id_duplicados(grid_2021q1):
    ts = grid_2021q1.head(13)["ts_close"]
    aligned, probs = _aligned_y_probs(5, ts)
    duplicado = pd.concat([probs, probs.iloc[[2]]], ignore_index=True)
    with pytest.raises(ValueError, match="article_id duplicados"):
        compute_news_features(aligned, duplicado, ts, halflife=13)
