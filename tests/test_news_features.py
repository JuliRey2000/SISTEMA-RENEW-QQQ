"""Tests de las 16 features escalares de noticias para S=4 segmentos y media ponderada por entity_weight."""
import numpy as np
import pandas as pd
import pytest

from src.features.news_features import NEWS_FEATURE_COLUMNS, compute_news_features, normalize_counts_by_regime


def test_news_features_4_segments_and_weighted_sentiment(grid_2021q1):
    grid = grid_2021q1.head(13)
    ts = grid["ts_close"]
    aligned = pd.DataFrame({
        "article_id": [0, 1, 2, 3],
        "ts_utc": pd.to_datetime([
            "2021-01-04 09:00",
            "2021-01-04 15:10",
            "2021-01-04 15:20",
            "2021-01-04 15:25",
        ], utc=True),
        "ts_close": [ts.iloc[0], ts.iloc[1], ts.iloc[1], ts.iloc[1]],
        "segment": ["company_off", "company_in", "company_in", "macro_in"],
        "time_known": [1, 1, 0, 1],
        "entity_weight": [0.10, 0.30, 0.10, 1.0],
    })
    # scores: art 0 = +0.3, art 1 = +0.5, art 2 = -0.1, art 3 = -0.4
    probs = pd.DataFrame({
        "article_id": [0, 1, 2, 3],
        "p_pos": [0.5, 0.7, 0.1, 0.1],
        "p_neg": [0.2, 0.2, 0.2, 0.5],
        "p_neu": [0.3, 0.1, 0.7, 0.4],
    })
    out = compute_news_features(aligned, probs, ts, halflife=13)
    assert list(out.columns) == NEWS_FEATURE_COLUMNS
    assert len(NEWS_FEATURE_COLUMNS) == 16
    assert len(out) == 13 and list(out.index) == list(range(13))
    assert out.loc[1, "n_company_in"] == 2 and out.loc[1, "n_company_off"] == 0
    assert out.loc[1, "n_macro_in"] == 1 and out.loc[1, "n_macro_off"] == 0
    # Media ponderada por entity_weight en company_in: (0.30 * 0.5 + 0.10 * (-0.1)) / (0.30 + 0.10) = 0.14 / 0.40 = 0.35
    assert abs(out.loc[1, "sent_mean_company_in"] - 0.35) < 1e-9
    assert abs(out.loc[1, "sent_mean_macro_in"] - (-0.4)) < 1e-9
    assert out.loc[1, "known_frac_company_in"] == 0.5
    assert out.loc[0, "n_company_off"] == 1 and abs(out.loc[0, "sent_mean_company_off"] - 0.3) < 1e-9
    assert abs(out.loc[0, "sent_ewm_company_off"] - 0.3) < 1e-9
    assert 0.0 < out.loc[1, "sent_ewm_company_off"] < 0.3
    assert (out.loc[2:, "n_company_in"] == 0).all()


def test_normalize_counts_by_regime():
    ts = pd.to_datetime([
        "2023-12-28 10:00", "2023-12-28 10:30", "2023-12-29 10:00", "2023-12-29 10:30",
        "2024-01-02 10:00", "2024-01-02 10:30", "2024-01-03 10:00", "2024-01-03 10:30",
    ], utc=True)
    # En 2023 media ~2, en 2024 media ~20 (cambio de escala 10x en switchover_date)
    counts = pd.Series([1.0, 3.0, 1.0, 3.0, 10.0, 30.0, 10.0, 30.0])
    normed = normalize_counts_by_regime(counts, ts, switchover_date="2024-01-01", window=4)
    assert len(normed) == len(counts)
    assert np.isfinite(normed).all()
    # Los regímenes escalados 10x producen valores normalizados equivalentes dentro de cada régimen
    np.testing.assert_allclose(normed.iloc[:4].to_numpy(), normed.iloc[4:].to_numpy(), atol=1e-6)


def _aligned_y_probs(n: int, ts):
    aligned = pd.DataFrame({
        "article_id": list(range(n)),
        "ts_utc": pd.to_datetime(["2021-01-04 15:10"] * n, utc=True),
        "ts_close": [ts.iloc[1]] * n,
        "segment": ["company_in"] * n,
        "time_known": [1] * n,
        "entity_weight": [0.05] * n,
    })
    probs = pd.DataFrame({"article_id": list(range(n)), "p_pos": [0.5] * n, "p_neg": [0.2] * n, "p_neu": [0.3] * n})
    return aligned, probs


def test_lanza_si_probs_no_cubre_los_articulos_alineados(grid_2021q1):
    ts = grid_2021q1.head(13)["ts_close"]
    aligned, probs = _aligned_y_probs(200, ts)
    with pytest.raises(ValueError, match="Cobertura de probs insuficiente"):
        compute_news_features(aligned, probs.iloc[:190], ts, halflife=13)
    out = compute_news_features(aligned, probs.iloc[:199], ts, halflife=13)
    assert out.loc[1, "n_company_in"] == 199


def test_lanza_si_probs_trae_article_id_duplicados(grid_2021q1):
    ts = grid_2021q1.head(13)["ts_close"]
    aligned, probs = _aligned_y_probs(5, ts)
    duplicado = pd.concat([probs, probs.iloc[[2]]], ignore_index=True)
    with pytest.raises(ValueError, match="article_id duplicados"):
        compute_news_features(aligned, duplicado, ts, halflife=13)
