"""Tests de la rejilla RTH de 30 minutos."""
from src.data.calendar import NY_TZ, build_rth_grid


def test_regular_session_has_13_bars_from_1000_to_1600():
    grid = build_rth_grid("2023-11-20", "2023-11-20")
    assert len(grid) == 13
    times = grid["ts_close"].dt.strftime("%H:%M").tolist()
    assert times[0] == "10:00" and times[-1] == "16:00"
    assert grid["bar_in_session"].tolist() == list(range(13))
    assert (grid["bars_in_session"] == 13).all()
    assert str(grid["ts_close"].dt.tz) == NY_TZ


def test_early_close_day_has_7_bars():
    # Viernes tras Acción de Gracias 2023: cierre 13:00
    grid = build_rth_grid("2023-11-24", "2023-11-24")
    assert len(grid) == 7
    assert grid["ts_close"].dt.strftime("%H:%M").iloc[-1] == "13:00"
    assert (grid["bars_in_session"] == 7).all()


def test_holiday_and_weekend_are_absent():
    grid = build_rth_grid("2023-11-22", "2023-11-27")
    days = sorted({str(d) for d in grid["session_date"]})
    assert days == ["2023-11-22", "2023-11-24", "2023-11-27"]


def test_grid_is_sorted_and_unique():
    grid = build_rth_grid("2021-01-04", "2021-01-15")
    assert grid["ts_close"].is_monotonic_increasing
    assert grid["ts_close"].is_unique
