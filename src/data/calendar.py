"""Calendario NYSE y rejilla de velas RTH.

Cada vela se identifica por su timestamp de CIERRE (`ts_close`) en
America/New_York. Una sesión regular produce 13 velas de 30 minutos con cierres
10:00, 10:30, ..., 16:00. Los cierres anticipados (13:00) producen 7 velas.
"""
from __future__ import annotations

import pandas as pd
import pandas_market_calendars as pmc

NY_TZ = "America/New_York"


def build_rth_grid(start: str, end: str, bar_minutes: int = 30) -> pd.DataFrame:
    """Construye la rejilla de cierres de vela RTH entre dos fechas inclusive."""
    calendar = pmc.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=start, end_date=end)
    step = pd.Timedelta(minutes=bar_minutes)
    rows: list[tuple] = []
    for session_ts, row in schedule.iterrows():
        open_ny = row["market_open"].tz_convert(NY_TZ)
        close_ny = row["market_close"].tz_convert(NY_TZ)
        closes = pd.date_range(open_ny + step, close_ny, freq=step)
        n_bars = len(closes)
        session_date = pd.Timestamp(session_ts).date()
        for i, ts in enumerate(closes):
            rows.append((ts, session_date, i, n_bars))
    grid = pd.DataFrame(rows, columns=["ts_close", "session_date", "bar_in_session", "bars_in_session"])
    grid["ts_close"] = pd.to_datetime(grid["ts_close"]).dt.tz_convert(NY_TZ)
    grid["bar_in_session"] = grid["bar_in_session"].astype("int8")
    grid["bars_in_session"] = grid["bars_in_session"].astype("int8")
    return grid.sort_values("ts_close").reset_index(drop=True)
