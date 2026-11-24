"""Tests del filtrado, deduplicación y auditoría de FNSPID sobre un CSV pequeño."""
import pandas as pd

from src.data.fnspid import build_news_parquet, format_fnspid_audit_report, load_universe_tickers, parse_fnspid_dates

HEADER = "Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,Lsa_summary,Luhn_summary,Textrank_summary,Lexrank_summary\n"
ROWS = [
    # AAPL y MSFT comparten URL -> un solo artículo con dos símbolos
    '2020-06-05 10:30:00 UTC,Apple and Microsoft rally,AAPL,http://x/1,Benzinga,A,Full body text here,Summary one.,,,\n',
    '2020-06-05 10:30:00 UTC,Apple and Microsoft rally,MSFT,http://x/1,Benzinga,A,Full body text here,Summary one.,,,\n',
    # FB es alias de META en U -> admitido
    '2014-12-15 15:00:00 UTC,Facebook ad growth,FB,http://x/fb,Reuters,A,Short body,FB summary.,,,\n',
    # IBM no está en U -> descartado
    '2020-06-05 11:00:00 UTC,IBM news,IBM,http://x/2,Reuters,A,body,S.,,,\n',
    # fuera del rango de fechas (< 2014-12-01) -> descartado
    '2014-11-01 10:00:00 UTC,Old Apple,AAPL,http://x/3,Reuters,A,body,S.,,,\n',
    # solo fecha -> medianoche -> time_known 0
    '2021-03-01,Tesla delivers,TSLA,,Lenta,A,body1234,Deliveries up.,,,\n',
    # sin URL y mismo título + minuto -> deduplicado por clave alternativa
    '2021-03-02 14:05:10 UTC,Nvidia beats,NVDA,,Lenta,A,nvidia article,Beat.,,,\n',
    '2021-03-02 14:05:40 UTC,Nvidia beats,NVDA,,Lenta,A,nvidia article,Beat.,,,\n',
]


def test_parse_dates_marks_midnight_as_unknown_time():
    ts, known = parse_fnspid_dates(pd.Series(["2020-06-05 10:30:00 UTC", "2021-03-01", "basura"]))
    assert str(ts.dt.tz) == "UTC"
    # Toda la fuente es "solo fecha": las horas de FNSPID no son fiables (Benzinga: 8-10 h de adelanto)
    assert known.tolist() == [0, 0, 0]
    assert ts.isna().tolist() == [False, False, True]
    assert ts.iloc[0] == pd.Timestamp("2020-06-05 00:00:00+00:00")


def test_sanitize_fnspid_drops_unreliable_tail_and_hours():
    from src.data.fnspid import FNSPID_LAST_RELIABLE_DATE, sanitize_fnspid

    news = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2020-04-28 12:06:19", "2023-12-10 00:00:00", "2023-12-16 03:00:00"], utc=True),
        "time_known": [1, 0, 1],
        "title": ["Mondelez Q1 EPS Beats", "ok", "Pre-Market Most Active for Jan 16, 2024"],
    })
    out = sanitize_fnspid(news, "2023-12-31")
    assert FNSPID_LAST_RELIABLE_DATE == "2023-12-10"
    assert out["title"].tolist() == ["Mondelez Q1 EPS Beats", "ok"]
    assert out["time_known"].tolist() == [0, 0]
    assert out["ts_utc"].iloc[0] == pd.Timestamp("2020-04-28 00:00:00+00:00")
    assert sanitize_fnspid(out, "2023-12-31").equals(out)


def test_build_news_parquet_filters_u_and_outputs_phase3_columns(tmp_path):
    csv_path = tmp_path / "news.csv"
    csv_path.write_text(HEADER + "".join(ROWS), encoding="utf-8")
    u_tickers = load_universe_tickers(tmp_path / "nonexistent_universe.json")
    assert "FB" in u_tickers and "PCLN" in u_tickers and "GOOG" in u_tickers
    assert "IBM" not in u_tickers

    out = build_news_parquet(
        csv_path,
        tmp_path / "news_ndx.parquet",
        u_tickers,
        start="2014-12-01",
        end="2023-12-31",
        chunksize=3,
    )
    assert out["article_id"].tolist() == [0, 1, 2, 3]
    assert out["ts_utc"].is_monotonic_increasing
    assert "text" not in out.columns  # text se construye en Fase 7
    for col in ("source", "category", "summary", "title", "article_len", "symbols"):
        assert col in out.columns
    assert (out["source"] == "fnspid").all()
    assert (out["category"] == "company").all()

    # Primer artículo: 2014-12-15 FB
    assert out.iloc[0]["symbols"] == ["FB"]
    assert out.iloc[0]["summary"] == "FB summary."
    assert out.iloc[0]["article_len"] == len("Short body")

    # Segundo artículo: AAPL + MSFT
    second = out.iloc[1]
    assert sorted(second["symbols"]) == ["AAPL", "MSFT"]
    assert second["title"] == "Apple and Microsoft rally"
    assert second["summary"] == "Summary one."
    assert second["article_len"] == len("Full body text here")
    assert second["time_known"] == 0

    # Tercer artículo: solo fecha -> time_known == 0
    assert out.iloc[2]["time_known"] == 0 and out.iloc[2]["symbols"] == ["TSLA"]
    assert out.iloc[3]["symbols"] == ["NVDA"]

    report_md = format_fnspid_audit_report(out)
    assert "Artículos únicos por año" in report_md
    assert "porcentaje con `time_known = 1`" in report_md
    assert "Histograma por hora ET" in report_md
    assert "Top 15 publishers" in report_md
    assert "2021-03-02" in report_md
