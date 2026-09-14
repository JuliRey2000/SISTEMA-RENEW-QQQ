"""Tests de la regla de alineación: in/off market, fin de semana, medianoche, DST y no fuga."""
import pandas as pd

from src.data.alignment import align_news
from src.data.calendar import build_rth_grid


def make_news(rows):
    df = pd.DataFrame(rows, columns=["article_id", "ts_utc", "time_known"])
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def test_alignment_rules_cover_all_cases():
    grid = build_rth_grid("2021-03-08", "2021-03-19")  # incluye el cambio a horario de verano del 2021-03-14
    news = make_news([
        (0, "2021-03-15 14:12:00", 1),  # lunes EDT (UTC-4): 10:12 ET -> vela 10:30, in
        (1, "2021-03-12 15:12:00", 1),  # viernes EST (UTC-5): 10:12 ET -> vela 10:30, in
        (2, "2021-03-15 21:00:00", 1),  # 17:00 EDT tras el cierre -> primera vela del martes, off
        (3, "2021-03-13 15:00:00", 1),  # sábado -> primera vela del lunes, off
        (4, "2021-03-16 00:00:00", 0),  # solo fecha: 20:00 EDT del 15 -> primera vela del 16, off
        (5, "2021-03-15 12:00:00", 1),  # 08:00 EDT premercado -> primera vela del mismo día, off
        (6, "2021-03-19 21:00:00", 1),  # tras el último cierre de la rejilla -> descartado
    ])
    out = align_news(news, grid)
    assert out["article_id"].tolist() == [0, 1, 2, 3, 4, 5]
    closes = out["ts_close"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    assert closes == [
        "2021-03-15 10:30", "2021-03-12 10:30", "2021-03-16 10:00",
        "2021-03-15 10:00", "2021-03-16 10:00", "2021-03-15 10:00",
    ]
    assert out["segment"].tolist() == ["in", "in", "off", "off", "off", "off"]
    assert out["time_known"].tolist() == [1, 1, 1, 1, 0, 1]
    # invariante de no fuga: el cierre de la vela es posterior a la publicación
    assert (out["ts_utc"] < out["ts_close"]).all()


def test_article_exactly_at_close_goes_to_next_bar():
    grid = build_rth_grid("2021-03-15", "2021-03-15")
    news = make_news([(0, "2021-03-15 14:30:00", 1)])  # 10:30:00 EDT exacto
    out = align_news(news, grid)
    assert out["ts_close"].dt.strftime("%H:%M").iloc[0] == "11:00"
    assert out["segment"].iloc[0] == "in"
