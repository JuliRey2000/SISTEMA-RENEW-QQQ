"""Tests de la regla de alineación (D7 y S=4 segmentos): company/macro x in/off, fin de semana, DST y no fuga."""
import pandas as pd

from src.data.alignment import align_news
from src.data.calendar import build_rth_grid


def make_news(rows):
    cols = ["article_id", "ts_utc", "time_known", "category", "source", "entity_weight"]
    normalized = []
    for r in rows:
        if len(r) == 3:
            normalized.append((*r, "company", "fnspid", 1.0))
        else:
            normalized.append(r)
    df = pd.DataFrame(normalized, columns=cols)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def test_alignment_rules_cover_all_cases():
    grid = build_rth_grid("2021-03-08", "2021-03-19")  # incluye el cambio a horario de verano del 2021-03-14
    news = make_news([
        (0, "2021-03-15 14:12:00", 1, "company", "fnspid", 0.15),  # lunes EDT (UTC-4): 10:12 ET -> vela 10:30, company_in
        (1, "2021-03-12 15:12:00", 1, "macro", "nyt", 1.0),       # viernes EST (UTC-5): 10:12 ET -> vela 10:30, macro_in
        (2, "2021-03-15 21:00:00", 1, "company", "av", 0.08),     # 17:00 EDT tras el cierre -> primera vela del martes, company_off
        (3, "2021-03-13 15:00:00", 1, "macro", "nyt", 1.0),       # sábado -> primera vela del lunes, macro_off
        (4, "2021-03-16 00:00:00", 0, "company", "fnspid", 0.12), # D7: solo fecha 2021-03-16 -> 23:59:59 ET del 16 -> primera vela del 17, company_off
        (5, "2021-03-15 12:00:00", 1, "company", "fnspid", 0.05), # 08:00 EDT premercado -> primera vela del mismo día, company_off
        (6, "2021-03-19 21:00:00", 1, "company", "fnspid", 0.10), # tras el último cierre de la rejilla -> descartado
    ])
    out = align_news(news, grid)
    assert out["article_id"].tolist() == [0, 1, 2, 3, 4, 5]
    closes = out["ts_close"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    assert closes == [
        "2021-03-15 10:30", "2021-03-12 10:30", "2021-03-16 10:00",
        "2021-03-15 10:00", "2021-03-17 10:00", "2021-03-15 10:00",
    ]
    assert out["segment"].tolist() == [
        "company_in", "macro_in", "company_off", "macro_off", "company_off", "company_off",
    ]
    assert out["time_known"].tolist() == [1, 1, 1, 1, 0, 1]
    assert out["category"].tolist() == ["company", "macro", "company", "macro", "company", "company"]
    assert out["source"].tolist() == ["fnspid", "nyt", "av", "nyt", "fnspid", "fnspid"]
    # invariante de no fuga: el cierre de la vela es posterior tanto a ts_utc como a ts_effective
    assert (out["ts_utc"] < out["ts_close"]).all()
    assert (out["ts_effective"] < out["ts_close"]).all()


def test_d7_article_with_only_date_never_falls_in_same_session():
    """Test explícito D7: un artículo con solo fecha D (time_known=0) nunca cae en una vela de la sesión D."""
    grid = build_rth_grid("2021-03-15", "2021-03-19")
    # Probamos tanto medianoche UTC ('2021-03-16 00:00:00Z') como medianoche ET ('2021-03-16 04:00:00Z')
    news = make_news([
        (0, "2021-03-16 00:00:00", 0, "company", "fnspid", 0.1),
        (1, "2021-03-16 04:00:00", 0, "macro", "nyt", 1.0),
    ])
    out = align_news(news, grid)
    session_dates = out["ts_close"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").tolist()
    assert all(d > "2021-03-16" for d in session_dates), f"Fuga en sesión D=2021-03-16: {session_dates}"
    assert session_dates == ["2021-03-17", "2021-03-17"]
    assert out["segment"].tolist() == ["company_off", "macro_off"]


def test_article_exactly_at_close_goes_to_next_bar():
    grid = build_rth_grid("2021-03-15", "2021-03-15")
    news = make_news([(0, "2021-03-15 14:30:00", 1)])  # 10:30:00 EDT exacto
    out = align_news(news, grid)
    assert out["ts_close"].dt.strftime("%H:%M").iloc[0] == "11:00"
    assert out["segment"].iloc[0] == "company_in"
