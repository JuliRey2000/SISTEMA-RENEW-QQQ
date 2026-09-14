"""Tests del filtrado y deduplicación de FNSPID sobre un CSV pequeño."""
import pandas as pd

from src.data.fnspid import build_news_parquet, parse_fnspid_dates
from src.data.nasdaq100 import NASDAQ100_TICKERS

HEADER = "Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,Lsa_summary,Luhn_summary,Textrank_summary,Lexrank_summary\n"
ROWS = [
    # AAPL y MSFT comparten URL -> un solo artículo con dos símbolos
    '2020-06-05 10:30:00 UTC,Apple and Microsoft rally,AAPL,http://x/1,Benzinga,A,body,Summary one.,,,\n',
    '2020-06-05 10:30:00 UTC,Apple and Microsoft rally,MSFT,http://x/1,Benzinga,A,body,Summary one.,,,\n',
    # IBM no está en el NDX -> descartado
    '2020-06-05 11:00:00 UTC,IBM news,IBM,http://x/2,Reuters,A,body,S.,,,\n',
    # fuera del rango de fechas -> descartado
    '2014-01-01 10:00:00 UTC,Old Apple,AAPL,http://x/3,Reuters,A,body,S.,,,\n',
    # solo fecha -> medianoche -> time_known 0
    '2021-03-01,Tesla delivers,TSLA,,Lenta,A,body,Deliveries up.,,,\n',
    # sin URL y mismo título + minuto -> deduplicado por clave alternativa
    '2021-03-02 14:05:10 UTC,Nvidia beats,NVDA,,Lenta,A,body,Beat.,,,\n',
    '2021-03-02 14:05:40 UTC,Nvidia beats,NVDA,,Lenta,A,body,Beat.,,,\n',
]


def test_parse_dates_marks_midnight_as_unknown_time():
    ts, known = parse_fnspid_dates(pd.Series(["2020-06-05 10:30:00 UTC", "2021-03-01", "basura"]))
    assert str(ts.dt.tz) == "UTC"
    assert known.tolist() == [1, 0, 0]
    assert ts.isna().tolist() == [False, False, True]


def test_build_news_parquet_filters_and_dedups(tmp_path):
    csv_path = tmp_path / "news.csv"
    csv_path.write_text(HEADER + "".join(ROWS), encoding="utf-8")
    out = build_news_parquet(csv_path, tmp_path / "news_ndx.parquet", NASDAQ100_TICKERS, "2015-01-01", "2023-12-31", chunksize=3, max_chars=30)
    assert out["article_id"].tolist() == [0, 1, 2]
    assert out["ts_utc"].is_monotonic_increasing
    first = out.iloc[0]
    assert sorted(first["symbols"]) == ["AAPL", "MSFT"]
    assert first["text"] == "Apple and Microsoft rally. Sum"  # truncado a 30 caracteres
    assert first["time_known"] == 1
    assert out.iloc[1]["time_known"] == 0 and out.iloc[1]["symbols"] == ["TSLA"]
    assert out.iloc[2]["symbols"] == ["NVDA"]
    reloaded = pd.read_parquet(tmp_path / "news_ndx.parquet")
    assert len(reloaded) == 3
