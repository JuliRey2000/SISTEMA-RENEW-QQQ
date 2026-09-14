"""Tests de las 8 features escalares de noticias, separadas in/off."""
import pandas as pd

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
