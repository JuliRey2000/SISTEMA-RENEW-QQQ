"""Tests de noticias macro: NYT Archive API y comunicados/actas del FOMC (sin red)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config
from src.data.fomc import (
    FOMC_MEETINGS,
    build_fomc_dataframe,
    extract_first_sentence,
    get_fomc_schedule,
    parse_fomc_calendars_html,
    parse_fomc_document_html,
)
from src.data.nyt import filter_nyt_docs, normalize_nyt_dir

FIXTURES = Path(__file__).parent / "fixtures"


def test_nyt_filter_and_midnight_et_detection(tmp_path):
    cfg = load_config("configs/default.yaml")
    raw_dir = tmp_path / "raw" / "nyt"
    raw_dir.mkdir(parents=True)
    sample_text = (FIXTURES / "nyt_archive_sample.json").read_text(encoding="utf-8")
    (raw_dir / "2024-06.json").write_text(sample_text, encoding="utf-8")

    payload = json.loads(sample_text)
    docs = payload["response"]["docs"]
    df = filter_nyt_docs(
        docs,
        allowed_desks=set(cfg.news.nyt.news_desks),
        macro_keywords=list(cfg.news.nyt.macro_keywords),
    )
    # De 4 artículos: Business (entra), Washington+tariff (entra), Politics sin keyword (sale), Culture (sale)
    assert len(df) == 2
    assert (df["source"] == "nyt").all()
    assert (df["category"] == "macro").all()

    # El primero (18:05:12 UTC = 14:05:12 EDT) tiene hora conocida (1)
    assert df.iloc[0]["title"] == "Fed Holds Rates Steady as Inflation Slowly Cools"
    assert int(df.iloc[0]["time_known"]) == 1

    # El segundo (04:00:00 UTC en junio = 00:00:00 EDT medianoche exacta en NY) -> time_known = 0
    assert df.iloc[1]["title"] == "Senate Debates Tariff Package"
    assert int(df.iloc[1]["time_known"]) == 0

    df_dir = normalize_nyt_dir(raw_dir, set(cfg.news.nyt.news_desks), list(cfg.news.nyt.macro_keywords))
    assert len(df_dir) == 2


def test_nyt_anomalous_repeated_timestamp_marks_time_known_zero():
    cfg = load_config("configs/default.yaml")
    # Simulamos 25 artículos donde 15 comparten exactamente la misma hora por defecto (11:11:11 UTC)
    docs = []
    for i in range(25):
        hhmmss = "11:11:11" if i < 15 else f"14:{i:02d}:23"
        docs.append({
            "web_url": f"https://www.nytimes.com/2016/05/{(i % 28) + 1:02d}/business/art-{i}.html",
            "abstract": "Stock market and inflation analysis.",
            "pub_date": f"2016-05-{(i % 28) + 1:02d}T{hhmmss}+0000",
            "news_desk": "Business",
            "section_name": "Business Day",
            "headline": {"main": f"Market Report {i}"},
        })
    df = filter_nyt_docs(docs, set(cfg.news.nyt.news_desks), list(cfg.news.nyt.macro_keywords))
    assert len(df) == 25
    # Los 15 con 11:11:11 repetido de forma anómala quedan con time_known = 0; los otros 10 con 1
    assert int((df["time_known"] == 0).sum()) == 15
    assert int((df["time_known"] == 1).sum()) == 10


def test_fomc_parser_and_historical_schedule():
    html = (FIXTURES / "fomc_statement_sample.html").read_text(encoding="utf-8")
    rec = parse_fomc_document_html(
        html=html,
        ts_et=pd.Timestamp("2024-06-12 14:00:00", tz="America/New_York"),
        url="https://www.federalreserve.gov/newsevents/pressreleases/monetary20240612a.htm",
        doc_type="FOMC_DECISION",
    )
    assert rec["title"] == "Recent indicators suggest that economic activity has continued to expand at a solid pace."
    assert "maintain the target range for the federal funds rate at 5-1/4 to 5-1/2 percent" in rec["summary"]
    assert rec["source"] == "fomc"
    assert rec["category"] == "macro"
    assert rec["time_known"] == 1
    # 14:00 EDT = 18:00 UTC
    assert rec["ts_utc"] == pd.Timestamp("2024-06-12 18:00:00+00:00")

    sched = get_fomc_schedule("2014-12-01", "2025-12-31")
    decisions = sched[sched["event_type"] == "FOMC_DECISION"]
    minutes = sched[sched["event_type"] == "FOMC_MINUTES"]
    # 8 reuniones ordinarias por año (2015..2025 = 88) + 1 en dic 2014 + 1 extra en oct 2019 + 2 extra en mar 2020 = 92 decisiones
    assert len(decisions) == 92
    assert len(minutes) == 89
    dec_2019 = decisions[pd.to_datetime(decisions["date"]).dt.year == 2019]
    assert len(dec_2019) == 9
    dec_2020 = decisions[pd.to_datetime(decisions["date"]).dt.year == 2020]
    assert len(dec_2020) == 10  # 7 ordinarias + 3 extraordinarias (3, 15 y 23 de marzo de 2020)

    df_fomc = build_fomc_dataframe(sched)
    assert len(df_fomc) == len(sched)
    assert (df_fomc["source"] == "fomc").all()
    assert (df_fomc["category"] == "macro").all()
    assert (df_fomc["time_known"] == 1).all()


def test_parse_fomc_calendars_html_matches_schedule():
    sample_pages = {
        "2019": '<p><a href="/newsevents/pressreleases/monetary20191011a.htm">Statement</a> (Released October 11, 2019)</p>',
        "2020": (
            '<p><a href="/newsevents/pressreleases/monetary20200315a.htm">Statement</a></p>'
            '<p>Minutes (Released April 08, 2020): <a href="/monetarypolicy/fomcminutes20200315.htm">HTML</a></p>'
            '<p><a href="/newsevents/pressreleases/monetary20200827a.htm">Statement on Longer-Run Goals and Monetary Policy Strategy</a></p>'
        ),
    }
    stmts, mins = parse_fomc_calendars_html(sample_pages)
    assert "2019-10-11" in stmts
    assert "2020-03-15" in stmts
    assert "2020-08-27" not in stmts
    assert mins["2020-03-15"] == "2020-04-08"


