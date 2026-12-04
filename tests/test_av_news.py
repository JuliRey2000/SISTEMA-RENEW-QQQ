"""Tests de Alpha Vantage NEWS_SENTIMENT: sonda, partición recursiva de ventanas y normalización."""
import json
from pathlib import Path

import numpy as np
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



# --- Capa HTTP, partición dentro del día y controles del informe -----------------------

class _FakeSession:
    """Sesión falsa de requests: devuelve en orden los textos dados."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        text = self.texts.pop(0)

        class _Resp:
            def raise_for_status(self_inner):
                return None

        resp = _Resp()
        resp.text = text
        return resp


TRAP_FEED = json.dumps({"items": "2", "feed": [
    {"title": "Netflix raises price of its Premium plan", "url": "http://x/1", "time_published": "20240610T120000"},
    {"title": "Notable Option Activity: 2,375 Calls per second", "url": "http://x/2", "time_published": "20240610T130000"},
]})


def test_fetch_accepts_feeds_whose_headlines_look_like_api_notices():
    """B1: un feed válido nunca se confunde con un aviso de límite o de endpoint premium."""
    from src.data.av_news import make_av_news_fetch

    session = _FakeSession([TRAP_FEED])
    fetch = make_av_news_fetch("CLAVE", session=session, sleep_fn=lambda _: None)
    payload = fetch({"tickers": "NFLX"})
    assert len(payload["feed"]) == 2 and session.calls == 1


def test_fetch_retries_unknown_notices_and_never_returns_a_payload_without_feed():
    from src.data.av_news import make_av_news_fetch

    note = '{"Note": "Our standard API call frequency is 75 calls per minute."}'
    session = _FakeSession([note, TRAP_FEED])
    sleeps = []
    fetch = make_av_news_fetch("CLAVE", session=session, retry_backoff_s=1.0, sleep_fn=sleeps.append)
    assert len(fetch({"tickers": "NFLX"})["feed"]) == 2
    assert sleeps == [1.0]

    unknown = '{"Information": "Please contact premium@alphavantage.co, key CLAVE"}'
    session = _FakeSession([unknown] * 3)
    fetch = make_av_news_fetch("CLAVE", session=session, max_retries=2, retry_backoff_s=0.0, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="unknown_info") as info:
        fetch({"tickers": "AAPL"})
    assert session.calls == 3 and "CLAVE" not in str(info.value)

    session = _FakeSession(['{"Error Message": "the parameter apikey is invalid or missing"}'])
    fetch = make_av_news_fetch("CLAVE", session=session, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="error"):
        fetch({"tickers": "AAPL"})


def test_fetch_retries_a_transient_unreadable_body_and_stops_if_it_persists():
    """Un cuerpo ilegible suelto (HTML de pasarela, JSON cortado, vacío) no aborta la descarga."""
    from src.data.av_news import make_av_news_fetch

    for garbage in ("", "<html>502 Bad Gateway</html>", TRAP_FEED[:40], "{}"):
        session = _FakeSession([garbage, TRAP_FEED])
        sleeps = []
        fetch = make_av_news_fetch("CLAVE", session=session, retry_backoff_s=1.0, sleep_fn=sleeps.append)
        assert len(fetch({"topics": "earnings"})["feed"]) == 2
        assert sleeps == [1.0] and session.calls == 2

    session = _FakeSession(["<html>CLAVE</html>"] * 3)
    fetch = make_av_news_fetch("CLAVE", session=session, max_retries=2, retry_backoff_s=0.0, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="other") as info:
        fetch({"topics": "earnings"})
    assert session.calls == 3 and "CLAVE" not in str(info.value)


def test_invalid_inputs_window_is_stored_as_marked_empty_and_reported(tmp_path):
    from src.data.av_news import make_av_news_fetch, scan_raw_windows

    session = _FakeSession(['{"Information": "Invalid inputs. Please refer to the API documentation."}'])
    fetch = make_av_news_fetch("CLAVE", session=session, sleep_fn=lambda _: None)
    n = download_window_recursive(
        tmp_path / "FB", "tickers", "FB", pd.Timestamp("2024-06-01"), pd.Timestamp("2024-06-30"),
        lambda kind, name, t_from, t_to: fetch({kind: name, "time_from": t_from, "time_to": t_to}),
        sleep_s=0.0,
    )
    assert n == 1
    stats = scan_raw_windows(tmp_path)
    assert stats["windows"] == 1 and stats["api_empty"] == ["FB/20240601T0000_20240630T2359"]


def test_response_without_feed_is_never_persisted(tmp_path):
    def fetch_without_feed(kind, name, t_from, t_to):
        return {"Information": "algo raro"}

    with pytest.raises(RuntimeError, match="sin `feed`"):
        download_window_recursive(
            tmp_path / "AAPL", "tickers", "AAPL", pd.Timestamp("2024-06-01"), pd.Timestamp("2024-06-30"),
            fetch_without_feed, sleep_s=0.0,
        )
    assert list((tmp_path / "AAPL").glob("*.json")) == []


def test_saturated_day_is_split_within_the_day_down_to_the_minute(tmp_path):
    """M2: con sort=EARLIEST una ventana diaria de 1000 perdía la sesión de EE. UU."""
    from src.data.av_news import scan_raw_windows

    calls = []

    def fake_fetch(kind, name, t_from, t_to):
        calls.append((t_from, t_to))
        # Toda ventana que contenga las 14:00 sigue saturada, hasta aislar ese minuto
        n = 1000 if t_from <= "20240612T1400" <= t_to else 3
        return {"feed": [{"url": f"http://x/{t_from}/{i}", "time_published": "20240612T140000"} for i in range(n)]}

    n_calls = download_window_recursive(
        tmp_path / "topic_x", "topics", "x", pd.Timestamp("2024-06-12"), pd.Timestamp("2024-06-12"),
        fake_fetch, sleep_s=0.0,
    )
    saved = sorted(p.name for p in (tmp_path / "topic_x").glob("*.json"))
    # La jornada queda cubierta entera y sin solapes, de 00:00 a 23:59
    assert saved[0].startswith("20240612T0000_") and saved[-1].endswith("_20240612T2359.json")
    bounds = [name[:-5].split("_") for name in saved]
    for (_, prev_to), (next_from, _) in zip(bounds, bounds[1:]):
        prev_end = pd.to_datetime(prev_to, format="%Y%m%dT%H%M")
        assert pd.to_datetime(next_from, format="%Y%m%dT%H%M") == prev_end + pd.Timedelta(minutes=1)
    assert "20240612T1400_20240612T1400.json" in saved
    stats = scan_raw_windows(tmp_path)
    assert stats["truncated"] == ["topic_x/20240612T1400_20240612T1400"]
    assert n_calls == len(calls) and n_calls > len(saved)

    def must_not_call(kind, name, t_from, t_to):
        raise AssertionError("No debe volver a llamar")

    again = download_window_recursive(
        tmp_path / "topic_x", "topics", "x", pd.Timestamp("2024-06-12"), pd.Timestamp("2024-06-12"),
        must_not_call, sleep_s=0.0,
    )
    assert again == 0


def test_probe_is_inconclusive_when_api_returns_no_articles(tmp_path):
    report_path = tmp_path / "av_news_probe.md"
    with pytest.raises(RuntimeError, match="no concluyente"):
        run_probe(lambda params: {"feed": [], "_av_info": "Invalid inputs."}, report_path)
    text = report_path.read_text(encoding="utf-8")
    assert "SONDA NO CONCLUYENTE" in text and "coherente con D4" not in text


def test_normalize_marks_midnight_as_unknown_time_and_skips_bookkeeping_files(tmp_path):
    raw_dir = tmp_path / "raw" / "av_news"
    (raw_dir / "AAPL").mkdir(parents=True)
    (raw_dir / "_calls.json").write_text('{"calls": 7}', encoding="utf-8")
    (raw_dir / "AAPL" / "roto.json").write_text("{no es json", encoding="utf-8")
    feed = {"feed": [
        {"title": "Solo fecha", "url": "http://x/a", "time_published": "20240610T000000",
         "ticker_sentiment": [{"ticker": "AAPL", "relevance_score": "0.9"}]},
        {"title": "Con hora", "url": "http://x/b", "time_published": "20240610T133000",
         "ticker_sentiment": [{"ticker": "AAPL", "relevance_score": "0.9"}]},
        {"title": "", "url": "http://x/c", "time_published": "20240610T140000"},
    ]}
    (raw_dir / "AAPL" / "20240601T0000_20240630T2359.json").write_text(json.dumps(feed), encoding="utf-8")
    df = normalize_av_news(raw_dir, tmp_path / "news_av.parquet", frozenset({"AAPL"}))
    assert df["title"].tolist() == ["Solo fecha", "Con hora"]
    assert df["time_known"].tolist() == [0, 1]
    assert df["article_id"].tolist() == [0, 1]


def test_report_has_monthly_table_and_flags_top10_gaps():
    from src.data.av_news import missing_top10_months

    df = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2024-01-15 15:00", "2024-02-15 15:00"], utc=True),
        "category": ["company", "company"],
        "symbols": [["AAPL"], ["FB"]],
        "title": ["a", "b"],
    })
    missing = missing_top10_months(df, ["AAPL", "META"])
    assert "AAPL:2024-01" not in missing and "AAPL:2024-02" in missing
    # Los alias cuentan para su entidad: FB -> META
    assert "META:2024-02" not in missing and "META:2024-01" in missing
    rep = format_av_news_report(df, n_calls=0, top10_entities=["AAPL", "META"], n_calls_total=12)
    assert "### 2024" in rep and "| `AAPL` | 1 | 0 |" in rep
    assert "AAPL:2024-02" in rep and "acumuladas" in rep
    assert "NO COMPROBADO" in format_av_news_report(df, n_calls=0)


def test_tz_check_detects_eastern_time_labelled_as_utc():
    from src.data.av_news import check_time_published_utc

    def corpus(shift_h: float) -> pd.DataFrame:
        rows = [
            ("2024-05-01 18:02", "Fed holds interest rates steady, flags lack of progress"),
            ("2024-06-12 12:31", "CPI inflation cools more than expected in May"),
            ("2024-09-18 18:01", "Fed cuts interest rates by half a point"),
            ("2024-12-18 19:03", "Fed lowers rates by a quarter point"),
        ]
        ts = pd.to_datetime([r[0] for r in rows], utc=True) + pd.Timedelta(hours=shift_h)
        return pd.DataFrame({"ts_utc": ts, "title": [r[1] for r in rows]})

    ok = check_time_published_utc(corpus(0.0))
    assert ok["verdict"] == "compatible con UTC" and 0 <= ok["median_offset_min"] <= 5
    bad = check_time_published_utc(corpus(-4.0))
    assert bad["verdict"].startswith("SOSPECHA DE HORA ET")
    assert check_time_published_utc(corpus(0.0).iloc[:1])["verdict"].startswith("NO CONCLUYENTE")


def test_sanitize_av_news_drops_contaminated_rows_and_removes_the_unreliable_hour():
    """Decisión D-a del 2026-12-04: la hora de AV no es fiable; fuentes y titulares con fecha contaminada fuera."""
    from src.data.av_news import sanitize_av_news

    df = pd.DataFrame({
        "ts_utc": pd.to_datetime([
            "2018-06-22 04:09:41", "2025-11-19 07:36:18", "2024-03-05 02:15:00",
            "2024-12-20 15:00:00", "2024-05-31 00:00:00", "2025-10-29 16:30:00",
        ], utc=True),
        "time_known": np.array([1, 1, 1, 1, 0, 1], dtype="int8"),
        "publisher": ["MarketBeat", "NVIDIA Newsroom", "Reuters", "Reuters", "Changelly", "MarketWatch"],
        "title": [
            "Invesco KBW Bank ETF (KBWB) Dividend Yield, Date & History",
            "NVIDIA Announces Financial Results for Third Quarter Fiscal 2026",
            "Apple shares fall after 2023 sales miss",
            "Chipmakers to watch in 2025",
            "16 Best AI Stocks to Buy in 2025",
            "FactSet stock underperforms Wednesday when compared to competitors",
        ],
    })
    out = sanitize_av_news(df, intraday_time=False, drop_publishers=["marketbeat"])
    # Fuera: el editor vetado y los tres titulares que citan un año posterior al del sello.
    assert out["publisher"].tolist() == ["Reuters", "MarketWatch"]
    # Sin hora: `time_known = 0` y sello en la medianoche UTC de su día de calendario UTC,
    # para que D7 lo lleve a la sesión siguiente a ese día (nunca a una vela anterior).
    assert (out["time_known"] == 0).all()
    assert out["ts_utc"].tolist() == [pd.Timestamp("2024-03-05", tz="UTC"), pd.Timestamp("2025-10-29", tz="UTC")]
    # Idempotente y sin tocar la entrada.
    assert sanitize_av_news(out, intraday_time=False, drop_publishers=["marketbeat"]).equals(out)
    assert df["time_known"].tolist() == [1, 1, 1, 1, 0, 1]

    kept = sanitize_av_news(df, intraday_time=True, drop_publishers=[])
    assert len(kept) == 3 and kept["time_known"].tolist() == [1, 1, 1]
    assert kept["ts_utc"].iloc[1] == pd.Timestamp("2024-03-05 02:15:00", tz="UTC")
