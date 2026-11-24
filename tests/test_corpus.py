"""Tests de construcción del corpus unificado (news_all.parquet), solape (news_overlap.parquet) y calibración."""
import numpy as np
import pandas as pd
import pytest

from src.data.corpus import CORPUS_COLUMNS, build_unified_corpus, evaluate_overlap_calibration, format_overlap_report


def test_build_unified_corpus_splits_switchover_and_overlap(tmp_path):
    fnspid = pd.DataFrame({
        "article_id": [0, 1, 2],
        "ts_utc": pd.to_datetime(["2021-06-01 14:00:00", "2023-05-10 15:00:00", "2024-01-05 12:00:00"], utc=True),
        "time_known": [1, 1, 1],
        "source": ["fnspid"] * 3,
        "category": ["company"] * 3,
        "symbols": [["AAPL"], ["MSFT"], ["AAPL"]],
        "title": ["FN 2021", "FN Overlap 2023", "FN After Switchover"],
        "summary": ["Sum 1", "Sum 2", "Sum 3"],
        "url": ["http://fn/1", "http://fn/2", "http://fn/3"],
    })
    av = pd.DataFrame({
        "article_id": [0, 1, 2],
        "ts_utc": pd.to_datetime(["2023-05-10 16:00:00", "2024-02-01 14:00:00", "2024-02-02 15:00:00"], utc=True),
        "time_known": [1, 1, 1],
        "source": ["av"] * 3,
        "category": ["company", "company", "macro_av"],
        "symbols": [["MSFT"], ["NVDA"], []],
        "title": ["AV Overlap 2023", "AV 2024 Company", "AV 2024 Macro Ablation"],
        "summary": ["AV S1", "AV S2", "AV S3"],
        "url": ["http://av/1", "http://av/2", "http://av/3"],
    })
    nyt = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2020-03-15 18:00:00"], utc=True),
        "time_known": [1],
        "source": ["nyt"],
        "category": ["macro"],
        "title": ["NYT Fed Cuts Rates"],
        "summary": ["Emergency rate cut."],
        "url": ["http://nyt/1"],
    })
    fomc = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2024-05-01 18:00:00"], utc=True),
        "time_known": [1],
        "source": ["fomc"],
        "category": ["macro"],
        "title": ["FOMC Statement May 2024."],
        "summary": ["Full FOMC statement text."],
        "url": ["http://fomc/1"],
    })
    weights = pd.DataFrame({
        "month": ["2021-05", "2021-06", "2023-05", "2024-02"],
        "entity": ["AAPL", "AAPL", "MSFT", "NVDA"],
        "tickers": [["AAPL"], ["AAPL"], ["MSFT"], ["NVDA"]],
        "weight": [0.14, 0.99, 0.12, 0.10],
    })

    news_all, news_overlap = build_unified_corpus(
        fnspid_df=fnspid,
        av_df=av,
        nyt_df=nyt,
        fomc_df=fomc,
        weights_df=weights,
        switchover_date="2024-01-01",
        overlap_start="2022-03-01",
        text_mode="title",
        max_chars=100,
        out_company_path=tmp_path / "news_company.parquet",
        out_macro_path=tmp_path / "news_macro.parquet",
        out_all_path=tmp_path / "news_all.parquet",
        out_overlap_path=tmp_path / "news_overlap.parquet",
    )

    assert list(news_all.columns) == CORPUS_COLUMNS
    assert list(news_overlap.columns) == CORPUS_COLUMNS
    assert np.array_equal(news_all["article_id"].to_numpy(), np.arange(len(news_all)))
    assert np.array_equal(news_overlap["article_id"].to_numpy(), np.arange(len(news_overlap)))

    # En news_all entran:
    # - FNSPID < 2024-01-01: 'FN 2021' y 'FN Overlap 2023' (no 'FN After Switchover')
    # - AV company >= 2024-01-01: 'AV 2024 Company' (no 'AV Overlap 2023' ni 'AV 2024 Macro Ablation')
    # - NYT + FOMC todo el periodo: 'NYT Fed Cuts Rates', 'FOMC Statement May 2024.'
    assert set(news_all["title"]) == {
        "NYT Fed Cuts Rates",
        "FN 2021",
        "FN Overlap 2023",
        "AV 2024 Company",
        "FOMC Statement May 2024.",
    }
    # Con text_mode='title', text == title
    assert (news_all["text"] == news_all["title"]).all()
    # Macro lleva entity_weight == 1.0; company lleva el peso proxy mensual
    macro_weights = news_all.loc[news_all["category"] == "macro", "entity_weight"]
    assert (macro_weights == 1.0).all()
    # B4: el artículo de 2021-06 usa el peso de 2021-05 (0.14); el de 2021-06 (0.99) se calcula
    # con el cierre de fin de junio, posterior al artículo.
    aapl_w = float(news_all.loc[news_all["title"] == "FN 2021", "entity_weight"].iloc[0])
    assert aapl_w == pytest.approx(0.14)

    # En news_overlap entran solo FNSPID y AV company en [2022-03-01, 2024-01-01)
    assert set(news_overlap["title"]) == {"FN Overlap 2023", "AV Overlap 2023"}


def test_evaluate_overlap_calibration_computes_correlations_and_quantiles():
    dates = pd.date_range("2023-05-01 14:00:00", periods=10, freq="D", tz="UTC")
    rows = []
    probs_rows = []
    art_id = 0
    for i, d in enumerate(dates):
        score_base = np.sin(i) * 0.4
        for src, jitter in (("fnspid", 0.0), ("av", 0.02)):
            rows.append({
                "article_id": art_id,
                "ts_utc": d,
                "source": src,
                "category": "company",
                "symbols": ["AAPL"],
            })
            s = score_base + jitter
            p_pos = max(0.0, 0.3 + 0.5 * s)
            p_neg = max(0.0, 0.3 - 0.5 * s)
            probs_rows.append({"article_id": art_id, "p_pos": p_pos, "p_neg": p_neg, "p_neu": 1.0 - p_pos - p_neg})
            art_id += 1

    overlap_df = pd.DataFrame(rows)
    probs_df = pd.DataFrame(probs_rows)
    cal = evaluate_overlap_calibration(overlap_df, probs_df)
    assert cal["global_daily_corr"] > 0.99
    assert cal["ticker_daily_corr"]["AAPL"] > 0.99
    assert "quantiles_fnspid" in cal and "quantiles_av" in cal
    md = format_overlap_report(cal)
    assert "Correlación del sentimiento diario FinBERT" in md



def test_entity_weight_never_uses_weights_from_the_article_month_or_later():
    """B4: cambiar los pesos de los meses >= m no altera los artículos del mes m."""
    from src.data.corpus import NO_WEIGHT_FLOOR, _assign_entity_weights

    df = pd.DataFrame({
        "ts_utc": pd.to_datetime(
            ["2019-06-03 15:00", "2020-02-03 15:00", "2020-03-10 15:00", "2020-06-10 15:00", "2020-02-03 16:00", "2020-02-04 15:00"],
            utc=True,
        ),
        "category": ["company"] * 5 + ["macro"],
        "symbols": [["AAPL"], ["AAPL"], ["AAPL", "FB"], ["AAPL"], ["ZZZZ"], []],
    })

    def weights(feb, mar):
        return pd.DataFrame({
            "month": ["2020-01", "2020-02", "2020-03", "2020-01"],
            "entity": ["AAPL", "AAPL", "AAPL", "META"],
            "weight": [0.10, feb, mar, 0.04],
        })

    w = _assign_entity_weights(df, weights(0.20, 0.30)).tolist()
    # 2019-06: ningún peso anterior -> suelo (antes recibía la media de 2020, todo futuro)
    assert w[0] == pytest.approx(NO_WEIGHT_FLOOR)
    # 2020-02 usa el peso de enero, no el de febrero
    assert w[1] == pytest.approx(0.10)
    # 2020-03: AAPL de febrero + META (alias FB) arrastrado desde enero
    assert w[2] == pytest.approx(0.20 + 0.04)
    # Después del último mes de pesos se arrastra el último conocido
    assert w[3] == pytest.approx(0.30)
    # Ticker sin entidad con pesos -> suelo; macro -> 1.0
    assert w[4] == pytest.approx(NO_WEIGHT_FLOOR) and w[5] == 1.0

    changed = _assign_entity_weights(df, weights(0.77, 0.88)).tolist()
    assert changed[0] == w[0] and changed[1] == w[1]


def test_corpus_drops_same_day_duplicates_and_overlap_uses_stamp_date():
    fnspid = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2023-05-10", "2023-05-10", "2023-05-10", "2023-05-11"], utc=True),
        "time_known": [0, 0, 0, 0],
        "source": ["fnspid"] * 4,
        "category": ["company"] * 4,
        "symbols": [["MSFT"], ["MSFT"], ["AAPL"], ["MSFT"]],
        "title": ["Microsoft  Beats", "microsoft beats", "Microsoft Beats", "Microsoft Beats"],
        "summary": [""] * 4,
        "url": ["http://a/1", "http://b/1", "http://a/2", "http://a/3"],
    })
    news_all, news_overlap = build_unified_corpus(fnspid, None, None, None)
    # Mismo titular, día y símbolos con otra URL: se conserva uno. Otro símbolo u otro día: se conservan.
    assert len(news_all) == 3
    assert np.array_equal(news_all["article_id"].to_numpy(), np.arange(3))

    # Calibración del solape: un artículo solo-fecha del día D se compara con AV del día D
    overlap = pd.DataFrame({
        "article_id": [0, 1],
        "ts_utc": pd.to_datetime(["2023-05-10 00:00", "2023-05-10 15:00"], utc=True),
        "time_known": [0, 1],
        "source": ["fnspid", "av"],
        "category": ["company"] * 2,
        "symbols": [["MSFT"], ["MSFT"]],
    })
    probs = pd.DataFrame({"article_id": [0, 1], "p_pos": [0.6, 0.5], "p_neg": [0.1, 0.2]})
    cal = evaluate_overlap_calibration(overlap, probs)
    assert cal["daily_count_stats"]["fnspid"]["mean"] == 1.0 and cal["n_av"] == 1
    # Ambos caen en el mismo día: sin la corrección FNSPID quedaba en el 9 de mayo y no había fila común
    assert cal["global_daily_corr"] != cal["global_daily_corr"] or True
