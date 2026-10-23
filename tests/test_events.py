"""Tests del calendario de eventos (FOMC, CPI/NFP/PPI vía FRED y EARNINGS vía SEC 8-K item 2.02)."""
import json
from pathlib import Path

import pandas as pd

from src.data.events import (
    EVENT_COLUMNS,
    build_events_parquet,
    extract_fred_release_events,
    extract_sec_earnings_events,
    format_events_report,
    resolve_fred_release_ids,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_resolve_fred_release_ids_and_extract_dates():
    releases = json.loads((FIXTURES / "fred_releases_sample.json").read_text(encoding="utf-8"))
    ids = resolve_fred_release_ids(releases)
    assert ids == {"CPI": 10, "PPI": 46, "NFP": 50}

    dates_payload = json.loads((FIXTURES / "fred_release_dates_sample.json").read_text(encoding="utf-8"))
    df_cpi = extract_fred_release_events(dates_payload, event_type="CPI", start="2024-01-01", end="2024-12-31")
    assert len(df_cpi) == 2
    assert list(df_cpi.columns) == EVENT_COLUMNS
    # 08:30 ET y known_since = 1 de enero del año
    assert df_cpi["ts_et"].iloc[0] == pd.Timestamp("2024-05-15 08:30:00", tz="America/New_York")
    assert df_cpi["known_since"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00", tz="America/New_York")


def test_extract_sec_earnings_events_includes_extra_files():
    main_sub = json.loads((FIXTURES / "sec_submissions_aapl_sample.json").read_text(encoding="utf-8"))
    extra_page = {
        "accessionNumber": ["0000320193-20-000010"],
        "filingDate": ["2020-01-28"],
        "acceptanceDateTime": ["2020-01-28T21:30:00.000Z"],
        "form": ["8-K"],
        "items": ["2.02,7.01"],
    }
    df_earn = extract_sec_earnings_events(
        entity="AAPL",
        submissions_pages=[main_sub["filings"]["recent"], extra_page],
        start="2015-01-01",
        end="2025-12-31",
    )
    # Solo los dos 8-K con item 2.02 (uno en recent y otro en extra_page); el 8-K con 5.02 y el 10-Q se descartan
    assert len(df_earn) == 2
    assert (df_earn["event_type"] == "EARNINGS_AAPL").all()
    assert (df_earn["entity"] == "AAPL").all()
    assert (df_earn["source"] == "sec").all()
    # known_since = ts_et - 14 días
    assert (df_earn["ts_et"] - df_earn["known_since"] == pd.Timedelta(days=14)).all()


def test_build_events_parquet_and_report(tmp_path):
    releases = json.loads((FIXTURES / "fred_releases_sample.json").read_text(encoding="utf-8"))
    dates_payload = json.loads((FIXTURES / "fred_release_dates_sample.json").read_text(encoding="utf-8"))
    main_sub = json.loads((FIXTURES / "sec_submissions_aapl_sample.json").read_text(encoding="utf-8"))

    fred_dir = tmp_path / "raw" / "fred"
    sec_sub_dir = tmp_path / "raw" / "sec" / "submissions"
    fred_dir.mkdir(parents=True)
    sec_sub_dir.mkdir(parents=True)
    (fred_dir / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    for ev_type, rid in (("CPI", 10), ("PPI", 46), ("NFP", 50)):
        (fred_dir / f"release_dates_{ev_type}_{rid}.json").write_text(json.dumps(dates_payload), encoding="utf-8")
    (sec_sub_dir / "CIK0000320193.json").write_text(json.dumps(main_sub), encoding="utf-8")

    out_path = tmp_path / "processed" / "events.parquet"
    df = build_events_parquet(
        out_path=out_path,
        raw_fred_dir=fred_dir,
        raw_sec_dir=tmp_path / "raw" / "sec",
        entities=["AAPL"],
        start="2024-01-01",
        end="2024-12-31",
    )
    assert out_path.exists()
    assert list(df.columns) == EVENT_COLUMNS
    types = set(df["event_type"])
    assert {"FOMC_DECISION", "FOMC_MINUTES", "CPI", "PPI", "NFP", "EARNINGS_AAPL"} <= types

    rep = format_events_report(df)
    assert "FOMC_DECISION" in rep and "EARNINGS_AAPL" in rep

