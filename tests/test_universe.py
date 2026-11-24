"""Tests de cálculo del universo NDX y pesos proxy mensuales con corrección de splits y sin lookahead."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.universe import (
    CANDIDATE_ENTITIES,
    compute_monthly_weights_and_universe,
    extract_shares_history,
    load_sec_user_agent,
    shares_at_month_end,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_candidate_entities_cover_spec_list_and_aliases():
    entities = {e.entity: e for e in CANDIDATE_ENTITIES}
    assert len(CANDIDATE_ENTITIES) == 40
    assert set(entities["GOOGL"].tickers) == {"GOOGL", "GOOG"}
    assert set(entities["META"].tickers) == {"META", "FB"}
    assert set(entities["BKNG"].tickers) == {"BKNG", "PCLN"}
    for required in ("AAPL", "MSFT", "AMZN", "NVDA", "TSLA", "AVGO", "ASML", "PDD", "BIDU", "CELG", "WBA"):
        assert required in entities


def test_extract_shares_history_dei_ifrs_and_empty():
    aapl_json = json.loads((FIXTURES / "sec_companyfacts_aapl.json").read_text(encoding="utf-8"))
    df_aapl = extract_shares_history(aapl_json)
    assert len(df_aapl) == 2
    assert list(df_aapl.columns) == ["end", "filed", "shares", "concept", "prio"]
    assert df_aapl["concept"].iloc[0] == "dei/EntityCommonStockSharesOutstanding"

    asml_json = json.loads((FIXTURES / "sec_companyfacts_asml_ifrs.json").read_text(encoding="utf-8"))
    df_asml = extract_shares_history(asml_json)
    assert len(df_asml) == 1
    assert df_asml["concept"].iloc[0].startswith("ifrs-full/")

    empty_json = json.loads((FIXTURES / "sec_companyfacts_empty.json").read_text(encoding="utf-8"))
    df_empty = extract_shares_history(empty_json)
    assert df_empty.empty


def test_extract_shares_history_sums_share_classes_within_filing():
    """Entidad con dos clases: se suman por (end, filed); un duplicado de otra presentación no se suma."""
    two_class_json = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            # 10-Q: Clase A + Clase B en la misma presentación
                            {"end": "2021-03-31", "filed": "2021-04-29", "val": 2_400_000_000, "accn": "0001-21-000010", "form": "10-Q"},
                            {"end": "2021-03-31", "filed": "2021-04-29", "val": 440_000_000, "accn": "0001-21-000010", "form": "10-Q"},
                            # 10-Q/A del mismo día que repite las mismas cifras: no debe duplicarlas
                            {"end": "2021-03-31", "filed": "2021-04-29", "val": 2_400_000_000, "accn": "0001-21-000011", "form": "10-Q/A"},
                            {"end": "2021-03-31", "filed": "2021-04-29", "val": 440_000_000, "accn": "0001-21-000011", "form": "10-Q/A"},
                            # Siguiente trimestre
                            {"end": "2021-06-30", "filed": "2021-07-29", "val": 2_390_000_000, "accn": "0001-21-000020", "form": "10-Q"},
                            {"end": "2021-06-30", "filed": "2021-07-29", "val": 430_000_000, "accn": "0001-21-000020", "form": "10-Q"},
                        ]
                    }
                }
            }
        }
    }
    df = extract_shares_history(two_class_json)
    assert len(df) == 2
    assert df["shares"].tolist() == pytest.approx([2_840_000_000.0, 2_820_000_000.0])
    assert shares_at_month_end(df, pd.Timestamp("2021-05-31")) == pytest.approx(2_840_000_000.0)
    assert shares_at_month_end(df, pd.Timestamp("2021-07-31")) == pytest.approx(2_820_000_000.0)


def test_googl_market_cap_uses_mean_class_price_times_total_shares():
    total_shares = 6_700_000_000  # A + B + C ya agregadas por la SEC
    googl_json = {"facts": {"us-gaap": {"CommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2021-06-30", "filed": "2021-07-28", "val": total_shares, "accn": "x"},
    ]}}}}}
    other_json = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2021-06-30", "filed": "2021-07-20", "val": 1_000_000_000, "accn": "y"},
    ]}}}}}
    ts = pd.to_datetime(["2021-07-30"])
    daily = {
        "GOOGL": pd.DataFrame({"timestamp": ts, "close": [2700.0], "split_coefficient": [1.0]}),
        "GOOG": pd.DataFrame({"timestamp": ts, "close": [2710.0], "split_coefficient": [1.0]}),
        "MSFT": pd.DataFrame({"timestamp": ts, "close": [1000.0], "split_coefficient": [1.0]}),
    }
    weights_df, _ = compute_monthly_weights_and_universe(
        facts_by_entity={"GOOGL": extract_shares_history(googl_json), "MSFT": extract_shares_history(other_json)},
        daily_by_ticker=daily,
        start_month="2021-07",
        end_month="2021-07",
        top_n=2,
    )
    mcap_googl = 0.5 * (2700.0 + 2710.0) * total_shares
    mcap_msft = 1000.0 * 1_000_000_000
    w = weights_df.set_index("entity")["weight"]
    assert w["GOOGL"] == pytest.approx(mcap_googl / (mcap_googl + mcap_msft))


def test_shares_at_month_end_no_lookahead_and_split_adjustment():
    aapl_json = json.loads((FIXTURES / "sec_companyfacts_aapl.json").read_text(encoding="utf-8"))
    shares_df = extract_shares_history(aapl_json)
    splits = pd.DataFrame({
        "timestamp": pd.to_datetime(["2020-08-31"]),
        "split_coefficient": [4.0],
    })

    # Antes de la primera presentación (2020-07-31) -> sin dato (no mira al futuro)
    assert shares_at_month_end(shares_df, pd.Timestamp("2020-06-30"), splits) is None

    # Julio 2020 (antes del split del 31 de agosto): acciones pre-split
    s_jul = shares_at_month_end(shares_df, pd.Timestamp("2020-07-31"), splits)
    assert s_jul == pytest.approx(4_275_634_000.0)

    # Agosto y Septiembre 2020 (tras el split 4:1 pero antes del 10-K del 30 de octubre):
    # multiplica por el factor de split 4.0 para casar con el precio sin ajustar post-split
    s_aug = shares_at_month_end(shares_df, pd.Timestamp("2020-08-31"), splits)
    s_sep = shares_at_month_end(shares_df, pd.Timestamp("2020-09-30"), splits)
    assert s_aug == pytest.approx(4_275_634_000.0 * 4.0)
    assert s_sep == pytest.approx(4_275_634_000.0 * 4.0)

    # Octubre 2020 (tras presentarse el 10-K el 2020-10-30): usa el nuevo recuento post-split sin volver a multiplicar
    s_oct = shares_at_month_end(shares_df, pd.Timestamp("2020-10-31"), splits)
    assert s_oct == pytest.approx(17_001_802_000.0)


def test_compute_monthly_weights_and_universe_sums_googl_goog_and_excludes_missing(tmp_path):
    aapl_json = json.loads((FIXTURES / "sec_companyfacts_aapl.json").read_text(encoding="utf-8"))
    asml_json = json.loads((FIXTURES / "sec_companyfacts_asml_ifrs.json").read_text(encoding="utf-8"))
    empty_json = json.loads((FIXTURES / "sec_companyfacts_empty.json").read_text(encoding="utf-8"))

    # Creamos una historia de acciones para GOOGL
    googl_json = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [{"end": "2020-06-30", "val": 680_000_000, "filed": "2020-07-15"}]
                    }
                }
            }
        }
    }
    facts_by_entity = {
        "AAPL": extract_shares_history(aapl_json),
        "ASML": extract_shares_history(asml_json),
        "GOOGL": extract_shares_history(googl_json),
        "PDD": extract_shares_history(empty_json),
    }
    daily_by_ticker = {
        "AAPL": pd.DataFrame({
            "timestamp": pd.to_datetime(["2020-07-31", "2020-08-31"]),
            "close": [425.0, 129.0],
            "split_coefficient": [1.0, 4.0],
        }),
        "ASML": pd.DataFrame({
            "timestamp": pd.to_datetime(["2020-07-31", "2020-08-31"]),
            "close": [350.0, 370.0],
            "split_coefficient": [1.0, 1.0],
        }),
        "GOOGL": pd.DataFrame({
            "timestamp": pd.to_datetime(["2020-07-31", "2020-08-31"]),
            "close": [1480.0, 1620.0],
            "split_coefficient": [1.0, 1.0],
        }),
        "GOOG": pd.DataFrame({
            "timestamp": pd.to_datetime(["2020-07-31", "2020-08-31"]),
            "close": [1485.0, 1630.0],
            "split_coefficient": [1.0, 1.0],
        }),
    }

    weights_path = tmp_path / "ndx_weights_monthly.parquet"
    uni_path = tmp_path / "news_universe.json"
    weights_df, uni = compute_monthly_weights_and_universe(
        facts_by_entity=facts_by_entity,
        daily_by_ticker=daily_by_ticker,
        start_month="2020-07",
        end_month="2020-08",
        top_n=2,
        weights_out_path=weights_path,
        universe_out_path=uni_path,
    )
    assert weights_path.exists() and uni_path.exists()
    for m, grp in weights_df.groupby("month"):
        assert float(grp["weight"].sum()) == pytest.approx(1.0)
    # Top 2 deben ser AAPL y GOOGL (superan ampliamente a ASML), y PDD queda excluida
    assert set(uni["entities"]) == {"AAPL", "GOOGL"}
    assert "PDD" in uni["excluded_entities"]
    assert uni["ticker_to_entity"]["GOOG"] == "GOOGL"
    assert uni["ticker_to_entity"]["FB"] == "META"
    assert uni["ticker_to_entity"]["PCLN"] == "BKNG"


def test_load_sec_user_agent_rejects_empty_or_placeholder(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        load_sec_user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "Nombre Apellido correo@ejemplo.edu")
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        load_sec_user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "Investigador Tesis user@uni.edu")
    assert load_sec_user_agent() == "Investigador Tesis user@uni.edu"



# --- B3: concepto por vigencia, respaldo ponderado y caducidad; B5: descarga tolerante ---

def _facts(point_rows, wavg_rows=()):
    """companyfacts mínimo: recuento puntual `dei` y media ponderada `us-gaap`."""
    facts = {"dei": {}, "us-gaap": {}}
    if point_rows:
        facts["dei"]["EntityCommonStockSharesOutstanding"] = {"units": {"shares": [
            {"end": e, "filed": f, "val": v, "accn": f"p-{i}"} for i, (e, f, v) in enumerate(point_rows)
        ]}}
    if wavg_rows:
        facts["us-gaap"]["WeightedAverageNumberOfSharesOutstandingBasic"] = {"units": {"shares": [
            {"start": s, "end": e, "filed": f, "val": v, "accn": f"w-{i}"} for i, (s, e, f, v) in enumerate(wavg_rows)
        ]}}
    return {"facts": facts}


def test_stale_point_concept_falls_back_to_weighted_average():
    """CMCSA/CHTR/REGN: el recuento puntual se quedó en 2010-2016 y se arrastraba hasta 2025."""
    from src.data.universe import shares_at_month_end as at_month_end

    df = extract_shares_history(_facts(
        point_rows=[("2010-01-31", "2010-02-23", 2_063_000_000)],
        wavg_rows=[
            ("2023-01-01", "2023-12-31", "2024-02-01", 4_100_000_000),   # acumulado del ejercicio
            ("2023-10-01", "2023-12-31", "2024-02-01", 4_000_000_000),   # trimestre
            ("2024-01-01", "2024-03-31", "2024-04-25", 3_950_000_000),
        ],
    ))
    assert set(df["concept"]) == {
        "dei/EntityCommonStockSharesOutstanding", "us-gaap/WeightedAverageNumberOfSharesOutstandingBasic",
    }
    # Se elige el dato más vigente ya presentado, no el primer concepto de la lista
    assert at_month_end(df, pd.Timestamp("2024-02-29")) == pytest.approx(4_000_000_000)
    assert at_month_end(df, pd.Timestamp("2024-04-30")) == pytest.approx(3_950_000_000)
    # Causalidad: antes de la presentación de 2024 solo se conoce el dato de 2010...
    assert at_month_end(df, pd.Timestamp("2010-03-31")) == pytest.approx(2_063_000_000)
    # ...que caduca: con más de 18 meses de antigüedad no hay dato
    assert at_month_end(df, pd.Timestamp("2015-12-31")) is None


def test_point_concept_wins_over_weighted_average_for_the_same_period():
    from src.data.universe import shares_at_month_end as at_month_end

    df = extract_shares_history(_facts(
        point_rows=[("2023-12-31", "2024-02-01", 1_000_000_000)],
        wavg_rows=[("2023-10-01", "2023-12-31", "2024-02-01", 1_050_000_000)],
    ))
    assert at_month_end(df, pd.Timestamp("2024-02-29")) == pytest.approx(1_000_000_000)


def test_shell_company_counts_and_unit_errors_are_dropped():
    """WBA (100 acciones), LIN (25.000) y PDD (5.057.540 en vez de 5.057.540.124)."""
    df = extract_shares_history(_facts(point_rows=[
        ("2014-11-30", "2014-12-30", 100),
        ("2022-12-31", "2023-04-26", 5_057_540_124),
        ("2023-12-31", "2024-04-25", 5_300_000_000),
        ("2024-12-31", "2025-04-28", 5_057_540),
        ("2024-12-31", "2025-04-29", 5_500_000_000),
    ]))
    assert sorted(df["shares"]) == [5_057_540_124, 5_300_000_000, 5_500_000_000]


def test_ads_ratio_divides_the_share_count_before_pricing():
    """PDD: el precio es por ADS (4 acciones ordinarias); sin la razón la capitalización sale x4."""
    months = pd.period_range("2024-01", "2024-01", freq="M")
    daily = pd.DataFrame({"timestamp": [pd.Timestamp("2024-01-31")], "close": [100.0]})
    shares = pd.DataFrame({
        "end": [pd.Timestamp("2023-12-31")], "filed": [pd.Timestamp("2024-01-15")],
        "shares": [4_000_000_000.0], "concept": ["x"], "prio": [0],
    })
    weights, _ = compute_monthly_weights_and_universe(
        facts_by_entity={"PDD": shares, "AAPL": shares},
        daily_by_ticker={"PDD": daily, "AAPL": daily},
        start_month=str(months[0]), end_month=str(months[-1]),
    )
    w = weights.set_index("entity")["weight"]
    assert w["AAPL"] == pytest.approx(0.8) and w["PDD"] == pytest.approx(0.2)


def test_price_download_tolerates_delisted_symbols_but_not_missing_megacaps(tmp_path):
    from src.data.universe import download_candidate_prices, price_tickers

    daily_csv = (FIXTURES / "av_daily_adjusted_sample.csv").read_text(encoding="utf-8")
    calls = []

    def fetch(symbol):
        calls.append(symbol)
        if symbol in ("CELG", "WBA"):
            return '{"Error Message": "Invalid API call. Please retry or visit the documentation."}'
        return daily_csv

    tickers = price_tickers()
    # Los alias que ya no cotizan no se piden: la serie del ticker vigente cubre su historia
    assert "FB" not in tickers and "PCLN" not in tickers and {"META", "BKNG", "GOOGL", "GOOG"} <= set(tickers)
    sleeps = []
    daily, missing = download_candidate_prices(tickers, lambda t: tmp_path / t, fetch, sleep_s=0.5, sleep_fn=sleeps.append)
    assert sorted(missing) == ["CELG", "WBA"] and "AAPL" in daily and "CELG" not in daily
    assert len(sleeps) == len(tickers)

    # Segunda pasada: solo se vuelven a pedir los que no tienen serie, y no se duerme por los cacheados
    calls.clear()
    sleeps.clear()
    download_candidate_prices(tickers, lambda t: tmp_path / t, fetch, sleep_s=0.5, sleep_fn=sleeps.append)
    assert sorted(calls) == ["CELG", "WBA"] and len(sleeps) == 2

    def fetch_without_meta(symbol):
        return '{"Error Message": "Invalid API call."}' if symbol == "META" else daily_csv

    with pytest.raises(RuntimeError, match="imprescindibles"):
        download_candidate_prices(tickers, lambda t: tmp_path / "otra" / t, fetch_without_meta, sleep_s=0.0)

    def fetch_rate_limited(symbol):
        return '{"Information": "Our standard API rate limit is 25 requests per day."}'

    # Un límite de tasa no es "símbolo sin serie": debe abortar, no anotarse como ausente
    with pytest.raises(RuntimeError, match="rate_limit"):
        download_candidate_prices(["AAPL"], lambda t: tmp_path / "rl" / t, fetch_rate_limited, sleep_s=0.0, sleep_fn=lambda _: None)
