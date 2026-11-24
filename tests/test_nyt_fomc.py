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
        intraday_time=True,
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
    # Por defecto NYT no aporta hora intradía: el titular es de la última versión del artículo
    assert (df_dir["time_known"] == 0).all()
    assert df_dir["ts_utc"].tolist() == df["ts_utc"].tolist()


def test_nyt_headline_published_before_the_event_never_lands_in_that_session():
    """`pub_date` 05:00 ET del día de la decisión, titular reescrito tras las 14:00 ET."""
    from src.data.alignment import align_news
    from src.data.calendar import build_rth_grid

    cfg = load_config("configs/default.yaml")
    docs = [{
        "web_url": "https://www.nytimes.com/2018/06/13/business/fed.html",
        "abstract": "The Federal Reserve raised rates.",
        "pub_date": "2018-06-13T09:00:07+0000",
        "news_desk": "Business",
        "section_name": "Business Day",
        "headline": {"main": "Fed Raises Interest Rates and Signals 2 More Increases Are Coming"},
    }]
    df = filter_nyt_docs(docs, set(cfg.news.nyt.news_desks), list(cfg.news.nyt.macro_keywords))
    df.insert(0, "article_id", [0])
    grid = build_rth_grid("2018-06-11", "2018-06-15", 30)
    aligned = align_news(df, grid, 30)
    assert str(aligned["ts_close"].iloc[0].date()) == "2018-06-14"
    assert aligned["segment"].iloc[0] == "macro_off"


def test_nyt_keywords_match_whole_words_and_skip_non_news_material():
    cfg = load_config("configs/default.yaml")

    def doc(title, desk="Washington", material="News", doc_type="article"):
        return {
            "web_url": f"https://www.nytimes.com/x/{abs(hash(title))}.html", "abstract": "",
            "pub_date": "2024-06-12T15:00:00+0000", "news_desk": desk, "section_name": desk,
            "headline": {"main": title}, "type_of_material": material, "document_type": doc_type,
        }

    docs = [
        doc("Federal Judge Briefed on Confederate Statue Case"),      # 'fed' solo como subcadena
        doc("The Fed Signals a Pause"),
        doc("Senators Weigh a New Tariff"),
        doc("A Banker Who Shaped Wall Street Dies at 90", desk="Business", material="Obituary (Obit)"),
        doc("Watch: Markets in 60 Seconds", desk="Business", doc_type="multimedia", material="Video"),
    ]
    df = filter_nyt_docs(docs, set(cfg.news.nyt.news_desks), list(cfg.news.nyt.macro_keywords))
    assert sorted(df["title"]) == ["Senators Weigh a New Tariff", "The Fed Signals a Pause"]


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
    df = filter_nyt_docs(docs, set(cfg.news.nyt.news_desks), list(cfg.news.nyt.macro_keywords), intraday_time=True)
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
    # El titular es la oración de la decisión, no la primera (que es una fórmula repetida)
    assert rec["title"] == (
        "In support of these goals, the Committee decided to maintain the target range "
        "for the federal funds rate at 5-1/4 to 5-1/2 percent."
    )
    assert rec["summary"].startswith("Recent indicators suggest")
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

    # Sin HTML no se inventa texto: ninguna fila, y los ausentes quedan listados
    df_fomc = build_fomc_dataframe(sched)
    assert len(df_fomc) == 0
    assert len(df_fomc.attrs["missing_docs"]) == len(sched)


# Estructura real de federalreserve.gov: cabecera con <p class="releaseTime"> sin cerrar y
# una lista de enlaces para compartir cuyo </div> cortaba el regex anterior; texto con
# doble codificación (UTF-8 leído como Latin-1) tal como quedó guardado en raw/fomc/.
REAL_LAYOUT_STATEMENT = """
<html><body><div id="content">
<div id="article">
    <div class="heading col-xs-12 col-sm-8 col-md-8">
        <p class="article__time">June 12, 2024</p>
        <h3 class="title">Federal Reserve issues FOMC statement</h3>
        <p class="releaseTime">For release at 2:00 p.m. EDT
        <ul class="list-unstyled">
            <li class="share btn-group"><a href="#">Share</a>
                <ul role="menu"><li class="shareDL__item"><a href="https://twitter.com/share">x</a></li></ul>
            </li>
        </ul>
    </div>
    <div class="col-xs-12 col-sm-8 col-md-8">
        <p>Recent indicators suggest that economic activity has continued to expand at a solid pace. Inflation has eased over the past year but remains elevated.</p>
        <p>The Committee seeks to achieve maximum employment. The Committeeâ\x80\x99s assessments will support the U.S. Treasury market. In support of its goals, the Committee decided to maintain the target range for the federal funds rate at 5-1/4 to 5-1/2 percent.</p>
        <p>Voting for the monetary policy action were Jerome H. Powell, Chair; John C. Williams, Vice Chair.</p>
        <p>For media inquiries, please email media@frb.gov or call 202-452-2955.</p>
        <p><a href="/x.htm">Implementation Note issued June 12, 2024</a></p>
    </div>
</div></div></body></html>
"""


def test_fomc_parser_reads_the_real_page_layout():
    """B2: los 92 comunicados salían con una frase de relleno en vez del texto."""
    rec = parse_fomc_document_html(
        html=REAL_LAYOUT_STATEMENT,
        ts_et=pd.Timestamp("2024-06-12 14:00:00", tz="America/New_York"),
        url="https://www.federalreserve.gov/newsevents/pressreleases/monetary20240612a.htm",
    )
    assert rec["title"].startswith("In support of its goals, the Committee decided to maintain the target range")
    assert rec["summary"].startswith("Recent indicators suggest")
    assert "Voting for the monetary policy action" in rec["summary"]
    # Ni cabecera, ni enlaces de compartir, ni líneas de trámite, ni relleno inventado
    for junk in ("For release at", "Share", "For media inquiries", "Implementation Note", "June 12, 2024 Federal", "released the FOMC"):
        assert junk not in rec["summary"]
    # Mojibake reparado y sin cortar en la abreviatura "U.S."
    assert "Committee\u2019s assessments will support the U.S. Treasury market." in rec["summary"]
    assert parse_fomc_document_html("", pd.Timestamp("2024-06-12 14:00", tz="America/New_York"), "u") is None


def test_fomc_minutes_title_is_the_policy_action_not_the_attendance_formula():
    html = """<div id="article"><div class="col-xs-12">
    <p>A joint meeting of the Federal Open Market Committee and the Board of Governors was held on Tuesday.</p>
    <p>PRESENT: Jerome H. Powell, Chair; John C. Williams, Vice Chair</p>
    <p><strong>Developments in Financial Markets and Open Market Operations</strong><br>The manager discussed developments.</p>
    <p><strong>Committee Policy Actions</strong><br>In their discussion of monetary policy for this meeting, members agreed to lower the target range by 25 basis points. Members noted risks.</p>
    </div></div>"""
    rec = parse_fomc_document_html(html, pd.Timestamp("2024-10-09 14:00", tz="America/New_York"), "u", doc_type="FOMC_MINUTES")
    assert rec["title"] == (
        "In their discussion of monetary policy for this meeting, members agreed to lower the target range by 25 basis points."
    )
    assert "PRESENT" not in rec["summary"]


def test_first_sentence_does_not_stop_at_abbreviations():
    text = "The Committee will support the U.S. Treasury market at 2 p.m. Eastern. Second sentence."
    assert extract_first_sentence(text) == "The Committee will support the U.S. Treasury market at 2 p.m. Eastern."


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


