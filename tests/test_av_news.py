"""Tests de Alpha Vantage NEWS_SENTIMENT: sonda, partición recursiva de ventanas y normalización."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.av_news import (
    download_window_recursive,
    format_av_news_report,
    normalize_av_news,
    parse_av_timestamp,
    run_probe,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_av_timestamp_utc():
    ts = parse_av_timestamp(pd.Series(["20241031T203000", "20220301T0815"]))
    assert str(ts.dt.tz) == "UTC"
    assert ts.iloc[0] == pd.Timestamp("2024-10-31 20:30:00+00:00")
    assert ts.iloc[1] == pd.Timestamp("2022-03-01 08:15:00+00:00")


def test_run_probe_writes_report_and_stops_if_before_2022_03(tmp_path):
    report_path = tmp_path / "av_news_probe.md"

    def fetch_ok(params):
        return {"feed": [{"time_published": "20220301T010500", "title": "Earliest item"}]}

    info = run_probe(fetch_ok, report_path)
    assert report_path.exists()
    assert info["aapl_earliest"] == "2022-03-01 01:05:00+00:00"
    assert "2022-03-01" in report_path.read_text(encoding="utf-8")

    def fetch_too_early(params):
        return {"feed": [{"time_published": "20210615T120000", "title": "Old item"}]}

    with pytest.raises(RuntimeError, match="antes de 2022-03"):
        run_probe(fetch_too_early, report_path)


def test_download_window_recursive_splits_when_1000_items(tmp_path):
    calls = []

    def fake_fetch(target_kind, target_name, t_from, t_to):
        calls.append((t_from, t_to))
        # La ventana del mes completo devuelve 1000 elementos -> fuerza partición en 2 mitades
        if t_from == "20240601T0000" and t_to == "20240630T2359":
            return {"feed": [{"url": f"http://x/{i}", "time_published": "20240610T120000"} for i in range(1000)]}
        return {"feed": [{"url": f"http://x/{t_from}", "time_published": "20240610T120000"}]}

    n_calls = download_window_recursive(
        out_dir=tmp_path / "AAPL",
        target_kind="tickers",
        target_name="AAPL",
        dt_from=pd.Timestamp("2024-06-01"),
        dt_to=pd.Timestamp("2024-06-30"),
        fetch_json=fake_fetch,
        sleep_s=0.0,
    )
    assert n_calls == 3  # 1 llamada al mes completo + 2 mitades
    saved = sorted(p.name for p in (tmp_path / "AAPL").glob("*.json"))
    assert len(saved) == 2
    assert saved[0].startswith("20240601T0000_")
    assert saved[1].endswith("_20240630T2359.json")

    # Segunda ejecución: reconoce las subventanas ya cacheadas y hace 0 llamadas
    n_calls_2 = download_window_recursive(
        out_dir=tmp_path / "AAPL",
        target_kind="tickers",
        target_name="AAPL",
        dt_from=pd.Timestamp("2024-06-01"),
        dt_to=pd.Timestamp("2024-06-30"),
        fetch_json=lambda *_: (_ for _ in ()).throw(AssertionError("No debe volver a llamar")),
        sleep_s=0.0,
    )
    assert n_calls_2 == 0


def test_normalize_av_news_deduplicates_and_assigns_categories(tmp_path):
    raw_dir = tmp_path / "raw" / "av_news" / "AAPL"
    raw_dir.mkdir(parents=True)
    sample_text = (FIXTURES / "av_news_sample.json").read_text(encoding="utf-8")
    (raw_dir / "20241001T0000_20241031T2359.json").write_text(sample_text, encoding="utf-8")

    out_parquet = tmp_path / "processed" / "news_av.parquet"
    df = normalize_av_news(
        raw_av_news_dir=tmp_path / "raw" / "av_news",
        out_path=out_parquet,
        universe_tickers=frozenset({"AAPL", "MSFT", "NVDA"}),
        relevance_min=0.25,
    )
    assert out_parquet.exists()
    # 3 elementos en el feed, pero 2 comparten URL -> 2 únicos
    assert len(df) == 2
    assert (df["source"] == "av").all()
    assert (df["time_known"] == 1).all()

    # Ordenados por ts_utc: primero 2024-05-01 (Fed -> relevance AAPL 0.05 < 0.25 -> symbols vacío -> macro_av)
    first = df.iloc[0]
    assert list(first["symbols"]) == []
    assert first["category"] == "macro_av"
    assert first["publisher"] == "Reuters"

    # Segundo: 2024-10-31 (Apple -> AAPL 0.92 >= 0.25, MSFT 0.10 < 0.25 -> symbols=['AAPL'] -> company)
    second = df.iloc[1]
    assert list(second["symbols"]) == ["AAPL"]
    assert second["category"] == "company"
    assert float(second["overall_sentiment_score"]) == pytest.approx(0.285)

    rep = format_av_news_report(df, n_calls=5, top10_entities=["AAPL"])
    assert "Llamadas API empleadas" in rep

