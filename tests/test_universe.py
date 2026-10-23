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
    assert list(df_aapl.columns) == ["end", "filed", "shares", "concept"]
    assert df_aapl["concept"].iloc[0] == "dei/EntityCommonStockSharesOutstanding"

    asml_json = json.loads((FIXTURES / "sec_companyfacts_asml_ifrs.json").read_text(encoding="utf-8"))
    df_asml = extract_shares_history(asml_json)
    assert len(df_asml) == 1
    assert df_asml["concept"].iloc[0].startswith("ifrs-full/")

    empty_json = json.loads((FIXTURES / "sec_companyfacts_empty.json").read_text(encoding="utf-8"))
    df_empty = extract_shares_history(empty_json)
    assert df_empty.empty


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

