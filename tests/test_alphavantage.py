"""Tests del descargador de Alpha Vantage, agregación 1m->30m y validación con fixtures (sin red)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import json

import requests

from src.data.alphavantage import (
    CSV_COLUMNS,
    DAILY_ADJUSTED_COLUMNS,
    AlphaVantageError,
    av_1m_to_databento_1m,
    classify_response,
    download_daily,
    download_range,
    format_validation_report,
    http_get_text,
    month_range,
    parse_csv,
    parse_daily_csv,
    resample_av_1m_dir_to_30m,
    validate_qqq_av,
)

FIXTURES = Path(__file__).parent / "fixtures"

CSV_OK = (
    "timestamp,open,high,low,close,volume\n"
    "2023-06-01 10:30:00,1.5,2.0,1.0,1.2,80\n"
    "2023-06-01 10:00:00,1.0,2.0,0.5,1.5,100\n"
)
PREMIUM = '{"Information": "Thank you for using Alpha Vantage! This is a premium endpoint. You may subscribe..."}'
# Mensajes de límite completos: mencionan "premium plans" como reclamo comercial.
RATE = json.dumps({"Information": (
    "Thank you for using Alpha Vantage! Our standard API rate limit is 25 requests per day. Please subscribe "
    "to any of the premium plans at https://www.alphavantage.co/premium/ to instantly remove all daily rate limits."
)})
RATE_BURST = json.dumps({"Information": (
    "Thank you for using Alpha Vantage! Please consider spreading out your free API requests more sparingly "
    "(1 request per second). You may subscribe to any of the premium plans at https://www.alphavantage.co/premium/ "
    "to lift the free key rate limit (25 requests per day), raise the per-second burst limit, and instantly "
    "unlock all premium endpoints"
)})


def csv_for(month: str) -> str:
    return CSV_OK.replace("2023-06", month)


def test_classify_response_kinds():
    assert classify_response(CSV_OK) == "csv"
    assert classify_response(PREMIUM) == "premium_endpoint"
    assert classify_response((FIXTURES / "av_premium_info.json").read_text(encoding="utf-8")) == "premium_endpoint"
    assert classify_response(RATE) == "rate_limit"
    assert classify_response((FIXTURES / "av_rate_limit_note.json").read_text(encoding="utf-8")) == "rate_limit"
    assert classify_response(RATE_BURST) == "rate_limit"
    assert classify_response('{"Error Message": "Invalid API call"}') == "error"
    assert classify_response('{"Information": "Invalid inputs. Please refer to the API documentation."}') == "invalid_inputs"
    assert classify_response('{"Information": "Mensaje nuevo que no conocemos"}') == "unknown_info"
    assert classify_response("<html>502 Bad Gateway</html>") == "other"


def test_classify_response_never_reads_the_news_feed():
    """B1: los titulares de un `feed` válido contienen las frases de los avisos de la API."""
    feed = {"items": "3", "feed": [
        {"title": "Netflix raises price of its Premium plan", "summary": "premium membership at Costco"},
        {"title": "Notable Friday Option Activity: 2,375 Calls on TSLA", "summary": "rate limit talk at the Fed"},
        {"title": "Nvidia's new chip generates 500 tokens per second", "summary": "75 calls per minute"},
    ]}
    assert classify_response(json.dumps(feed)) == "json_ok"
    assert classify_response('{"items": "0", "feed": []}') == "json_ok"


def test_parse_csv_sorts_ascending_and_keeps_columns():
    df = parse_csv(CSV_OK)
    assert list(df.columns) == CSV_COLUMNS
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2023-06-01 10:00:00")


def test_parse_daily_adjusted_fixture():
    text = (FIXTURES / "av_daily_adjusted_sample.csv").read_text(encoding="utf-8")
    df = parse_daily_csv(text, adjusted=True)
    assert list(df.columns) == DAILY_ADJUSTED_COLUMNS
    assert df["timestamp"].is_monotonic_increasing
    assert float(df.loc[df["timestamp"] == pd.Timestamp("2023-03-20"), "dividend_amount"].iloc[0]) == pytest.approx(0.5022)


def test_month_range_inclusive():
    assert month_range("2023-06-01", "2023-08-31") == ["2023-06", "2023-07", "2023-08"]


def test_csv_months_are_cached_as_parquet(tmp_path):
    report = download_range("QQQ", "2023-06-01", "2023-07-31", tmp_path, fetch=lambda s, m: csv_for(m), sleep_s=0)
    assert report.completed == ["2023-06", "2023-07"]
    assert report.stop_reason is None
    df = pd.read_parquet(tmp_path / "2023-06.parquet")
    assert list(df.columns) == CSV_COLUMNS and len(df) == 2
    assert list(tmp_path.glob("*.tmp")) == []


def test_rate_limit_retries_with_backoff_and_succeeds(tmp_path):
    note_text = (FIXTURES / "av_rate_limit_note.json").read_text(encoding="utf-8")
    responses = [note_text, note_text, CSV_OK]
    sleeps = []

    def fetch(symbol, month):
        return responses.pop(0)

    report = download_range(
        "QQQ", "2023-06-01", "2023-06-30", tmp_path,
        fetch=fetch, sleep_s=0, sleep_fn=sleeps.append, max_retries=3, retry_backoff_s=2.0,
    )
    assert report.completed == ["2023-06"]
    assert report.stop_reason is None
    assert sleeps == [2.0, 4.0]


def test_rate_limit_stops_when_retries_exhausted(tmp_path):
    note_text = (FIXTURES / "av_rate_limit_note.json").read_text(encoding="utf-8")
    sleeps = []
    report = download_range(
        "QQQ", "2023-06-01", "2023-07-31", tmp_path,
        fetch=lambda s, m: note_text, sleep_s=0, sleep_fn=sleeps.append, max_retries=2, retry_backoff_s=1.0,
    )
    assert report.stop_reason == "rate_limit"
    assert report.pending == ["2023-06", "2023-07"]
    assert sleeps == [1.0, 2.0]


def test_premium_response_stops_cleanly_without_writing(tmp_path):
    calls = []

    def fetch(symbol, month):
        calls.append(month)
        return PREMIUM

    report = download_range("QQQ", "2023-06-01", "2023-08-31", tmp_path, fetch=fetch, sleep_s=0)
    assert report.stop_reason == "premium_endpoint"
    assert report.pending == ["2023-06", "2023-07", "2023-08"]
    assert calls == ["2023-06"]
    assert list(tmp_path.glob("*.parquet")) == []


def test_cached_month_is_not_refetched(tmp_path):
    download_range("QQQ", "2023-06-01", "2023-06-30", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=0)

    def fetch_must_not_be_called(symbol, month):
        raise AssertionError("no debe pedir un mes ya cacheado")

    report = download_range("QQQ", "2023-06-01", "2023-06-30", tmp_path, fetch=fetch_must_not_be_called, sleep_s=0)
    assert report.skipped == ["2023-06"] and report.completed == []


def test_sleep_is_called_between_calls(tmp_path):
    sleeps = []
    download_range("QQQ", "2023-06-01", "2023-08-31", tmp_path, fetch=lambda s, m: csv_for(m), sleep_s=1.5, sleep_fn=sleeps.append)
    assert sleeps == [1.5, 1.5]


def test_wrong_month_or_empty_csv_is_never_cached(tmp_path):
    """Un mes cacheado no se vuelve a pedir: no puede guardarse un mes equivocado o vacío."""
    report = download_range("QQQ", "2023-06-01", "2023-08-31", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=0)
    assert report.completed == ["2023-06"]
    assert report.stop_reason == "wrong_month"
    assert report.pending == ["2023-07", "2023-08"]
    assert sorted(f.name for f in tmp_path.glob("*.parquet")) == ["2023-06.parquet"]

    empty_dir = tmp_path / "vacio"
    header_only = "timestamp,open,high,low,close,volume\n"
    report = download_range("QQQ", "2023-06-01", "2023-06-30", empty_dir, fetch=lambda s, m: header_only, sleep_s=0)
    assert report.stop_reason == "empty_csv"
    assert list(empty_dir.glob("*.parquet")) == []


def test_error_message_stops_with_detail_and_without_writing(tmp_path):
    text = '{"Error Message": "Invalid API call. Please retry or visit the documentation."}'
    report = download_range("QQQ", "2023-06-01", "2023-07-31", tmp_path, fetch=lambda s, m: text, sleep_s=0)
    assert report.stop_reason == "error"
    assert "Invalid API call" in report.stop_detail
    assert list(tmp_path.glob("*.parquet")) == []


def test_download_daily_raises_typed_error_for_unknown_symbol(tmp_path):
    with pytest.raises(AlphaVantageError) as info:
        download_daily("FB", tmp_path, fetch=lambda s: '{"Error Message": "Invalid API call."}')
    assert info.value.kind == "error"
    assert not (tmp_path / "full.parquet").exists()
    header_only = ",".join(DAILY_ADJUSTED_COLUMNS) + "\n"
    with pytest.raises(AlphaVantageError) as info:
        download_daily("CELG", tmp_path, fetch=lambda s: header_only)
    assert info.value.kind == "empty_csv"


class _FailingSession:
    """Sesión falsa: falla `n_fail` veces con la URL completa en el mensaje, como hace requests."""

    def __init__(self, n_fail: int):
        self.n_fail = n_fail
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if self.calls <= self.n_fail:
            raise requests.ConnectionError(f"HTTPSConnectionPool: {url}?function=X&apikey={params['apikey']}")

        class _Resp:
            text = CSV_OK

            def raise_for_status(self):
                return None

        return _Resp()


def test_http_get_text_retries_network_errors_and_never_leaks_the_key():
    sleeps = []
    session = _FailingSession(n_fail=2)
    text = http_get_text(session, {"apikey": "CLAVE_FICTICIA_123"}, max_retries=3, retry_backoff_s=1.0, sleep_fn=sleeps.append)
    assert text == CSV_OK and session.calls == 3 and sleeps == [1.0, 2.0]

    session = _FailingSession(n_fail=99)
    with pytest.raises(RuntimeError) as info:
        http_get_text(session, {"apikey": "CLAVE_FICTICIA_123"}, max_retries=1, retry_backoff_s=0.0, sleep_fn=lambda _: None)
    assert "CLAVE_FICTICIA_123" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_download_daily_is_idempotent(tmp_path):
    text = (FIXTURES / "av_daily_adjusted_sample.csv").read_text(encoding="utf-8")
    calls = []

    def fetch_daily(symbol):
        calls.append(symbol)
        return text

    out = download_daily("QQQ", tmp_path, fetch=fetch_daily, adjusted=True)
    assert out == tmp_path / "full.parquet"
    assert out.exists() and len(calls) == 1
    # Segunda llamada no vuelve a descargar
    out2 = download_daily("QQQ", tmp_path, fetch=fetch_daily, adjusted=True)
    assert out2 == out and len(calls) == 1


def test_av_1m_to_databento_1m_and_resample_to_30m(tmp_path):
    csv_1m = (FIXTURES / "av_intraday_1min_sample.csv").read_text(encoding="utf-8")
    df_1m_raw = parse_csv(csv_1m)
    db_1m, label = av_1m_to_databento_1m(df_1m_raw, symbol="QQQ")
    assert label == "start"
    # 09:30 EDT = 13:30 UTC
    assert db_1m["ts_event"].iloc[0] == pd.Timestamp("2023-06-01 13:30:00+00:00")

    # También funciona si el proveedor etiqueta al final del minuto (09:31)
    df_end = df_1m_raw.copy()
    df_end["timestamp"] = df_end["timestamp"] + pd.Timedelta(minutes=1)
    db_1m_end, label_end = av_1m_to_databento_1m(df_end, symbol="QQQ")
    assert label_end == "end"
    assert db_1m_end["ts_event"].iloc[0] == pd.Timestamp("2023-06-01 13:30:00+00:00")

    in_dir = tmp_path / "av" / "qqq_1min"
    out_dir = tmp_path / "av" / "qqq_30min_from_1m"
    in_dir.mkdir(parents=True)
    df_1m_raw.to_parquet(in_dir / "2023-06.parquet", index=False)
    written = resample_av_1m_dir_to_30m(in_dir, out_dir, symbol="QQQ")
    assert written == ["2023-06"]
    df_30m = pd.read_parquet(out_dir / "2023-06.parquet")
    assert df_30m["timestamp"].tolist() == [
        pd.Timestamp("2023-06-01 10:00:00"),
        pd.Timestamp("2023-06-01 10:30:00"),
        pd.Timestamp("2023-06-01 16:00:00"),
    ]
    assert float(df_30m["open"].iloc[0]) == pytest.approx(348.10)
    assert float(df_30m["close"].iloc[0]) == pytest.approx(349.10)
    assert int(df_30m["volume"].iloc[0]) == 125400 + 98200 + 110300


def test_validate_qqq_av_computes_metrics():
    ts = pd.date_range("2023-06-01 10:00", periods=13, freq="30min", tz="America/New_York")
    close = np.linspace(348.0, 352.0, 13)
    df_proc = pd.DataFrame({
        "ts_close": ts,
        "open": close - 0.1, "high": close + 0.2, "low": close - 0.2, "close": close,
        "volume": np.full(13, 200_000, dtype="int64"),
        "session_date": ts.date, "bar_in_session": np.arange(13), "bars_in_session": 13,
        "imputed": False,
    })
    df_av_30m = pd.DataFrame({
        "timestamp": (ts - pd.Timedelta(minutes=30)).tz_localize(None),
        "open": close - 0.1, "high": close + 0.2, "low": close - 0.2, "close": close,
        "volume": np.full(13, 200_000, dtype="int64"),
    })
    df_db = df_proc.copy()
    df_db["volume"] = 80_000
    df_daily = pd.DataFrame({
        "timestamp": [pd.Timestamp("2023-06-01")],
        "open": [347.9], "high": [352.2], "low": [347.8], "close": [352.0],
        "adjusted_close": [352.0], "volume": [2_600_000],
        "dividend_amount": [0.0], "split_coefficient": [1.0],
    })
    metrics = validate_qqq_av(
        processed_av=df_proc,
        grid_expected=df_proc[["ts_close", "session_date", "bar_in_session", "bars_in_session"]],
        av_30m_direct=df_av_30m,
        databento_30m=df_db,
        daily_adjusted=df_daily,
    )
    assert metrics["missing_sessions"] == 0
    assert metrics["imputed_pct"] == 0.0
    assert metrics["corr_1m_vs_30m"] > 0.999
    assert metrics["corr_av_vs_databento"] > 0.99
    assert metrics["mean_vol_av"] > metrics["mean_vol_databento"]
    assert metrics["daily_close_median_diff_bps"] < 1.0
    assert "`sesiones_completas`: **PASA**" in format_validation_report(metrics)


def test_validate_counts_fully_imputed_sessions_as_missing():
    """El procesado contiene todas las sesiones de la rejilla: una sesión 100 % imputada falta."""
    frames = []
    for day, imputed in (("2023-06-01", False), ("2023-06-02", True)):
        ts = pd.date_range(f"{day} 10:00", periods=13, freq="30min", tz="America/New_York")
        frames.append(pd.DataFrame({
            "ts_close": ts, "open": 348.0, "high": 348.0, "low": 348.0, "close": 348.0,
            "volume": 0 if imputed else 200_000,
            "session_date": ts.date, "bar_in_session": np.arange(13), "bars_in_session": 13,
            "imputed": imputed,
        }))
    df_proc = pd.concat(frames, ignore_index=True)
    metrics = validate_qqq_av(df_proc, df_proc[["ts_close", "session_date", "bar_in_session", "bars_in_session"]])
    assert metrics["n_expected_sessions"] == 2
    assert metrics["missing_sessions"] == 1
    assert [str(d) for d in metrics["missing_session_dates"]] == ["2023-06-02"]
    report = format_validation_report(metrics)
    assert "`sesiones_completas`: **FALLA**" in report and "2023-06-02" in report
