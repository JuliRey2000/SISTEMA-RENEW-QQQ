"""Tests del descargador con respuestas simuladas (sin red)."""
import pandas as pd
import pytest

from src.data.alphavantage import CSV_COLUMNS, classify_response, download_range, month_range, parse_csv

CSV_OK = (
    "timestamp,open,high,low,close,volume\n"
    "2023-06-01 10:30:00,1.5,2.0,1.0,1.2,80\n"
    "2023-06-01 10:00:00,1.0,2.0,0.5,1.5,100\n"
)
PREMIUM = '{"Information": "Thank you for using Alpha Vantage! This is a premium endpoint. You may subscribe..."}'
RATE = '{"Information": "Thank you for using Alpha Vantage! ... free key rate limit (25 requests per day) ..."}'


def test_classify_response_kinds():
    assert classify_response(CSV_OK) == "csv"
    assert classify_response(PREMIUM) == "premium_endpoint"
    assert classify_response(RATE) == "rate_limit"
    assert classify_response('{"Error Message": "Invalid API call"}') == "other"


def test_parse_csv_sorts_ascending_and_keeps_columns():
    df = parse_csv(CSV_OK)
    assert list(df.columns) == CSV_COLUMNS
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2023-06-01 10:00:00")


def test_month_range_inclusive():
    assert month_range("2023-06-01", "2023-08-31") == ["2023-06", "2023-07", "2023-08"]


def test_csv_months_are_cached_as_parquet(tmp_path):
    report = download_range("QQQ", "2023-06-01", "2023-07-31", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=0)
    assert report.completed == ["2023-06", "2023-07"]
    assert report.stop_reason is None
    df = pd.read_parquet(tmp_path / "2023-06.parquet")
    assert list(df.columns) == CSV_COLUMNS and len(df) == 2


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
    download_range("QQQ", "2023-06-01", "2023-08-31", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=1.5, sleep_fn=sleeps.append)
    assert sleeps == [1.5, 1.5]
