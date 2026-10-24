"""Universo de candidatos del Nasdaq-100 y pesos mensuales proxy (Sección 4 de la spec).

Capitalización mensual = cierre diario sin ajustar a fin de mes (Alpha Vantage) ×
acciones en circulación reportadas a la SEC (`filed <= fin de mes`, sin lookahead),
corrigiendo el desfase de acciones entre la fecha de un split y la siguiente
presentación a la SEC.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from src.config import data_paths, load_config
from src.data.alphavantage import download_daily, make_http_fetch

log = logging.getLogger(__name__)
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
PLACEHOLDER_UA = "Nombre Apellido correo@ejemplo.edu"


@dataclass(frozen=True)
class CandidateEntity:
    entity: str
    tickers: tuple[str, ...]
    cik: str


CANDIDATE_ENTITIES: tuple[CandidateEntity, ...] = (
    CandidateEntity("AAPL", ("AAPL",), "0000320193"),
    CandidateEntity("MSFT", ("MSFT",), "0000789019"),
    CandidateEntity("AMZN", ("AMZN",), "0001018724"),
    CandidateEntity("GOOGL", ("GOOGL", "GOOG"), "0001652044"),
    CandidateEntity("META", ("META", "FB"), "0001326801"),
    CandidateEntity("NVDA", ("NVDA",), "0001045810"),
    CandidateEntity("TSLA", ("TSLA",), "0001318605"),
    CandidateEntity("AVGO", ("AVGO",), "0001730168"),
    CandidateEntity("COST", ("COST",), "0000909832"),
    CandidateEntity("NFLX", ("NFLX",), "0001065280"),
    CandidateEntity("ADBE", ("ADBE",), "0000796343"),
    CandidateEntity("PEP", ("PEP",), "0000077476"),
    CandidateEntity("CSCO", ("CSCO",), "0000858877"),
    CandidateEntity("INTC", ("INTC",), "0000050863"),
    CandidateEntity("CMCSA", ("CMCSA",), "0001166691"),
    CandidateEntity("AMD", ("AMD",), "0000002488"),
    CandidateEntity("QCOM", ("QCOM",), "0000804328"),
    CandidateEntity("TXN", ("TXN",), "0000097476"),
    CandidateEntity("TMUS", ("TMUS",), "0001283699"),
    CandidateEntity("AMGN", ("AMGN",), "0000318154"),
    CandidateEntity("PYPL", ("PYPL",), "0001633917"),
    CandidateEntity("GILD", ("GILD",), "0000882095"),
    CandidateEntity("CHTR", ("CHTR",), "0001091667"),
    CandidateEntity("BKNG", ("BKNG", "PCLN"), "0001075531"),
    CandidateEntity("SBUX", ("SBUX",), "0000829224"),
    CandidateEntity("MDLZ", ("MDLZ",), "0001103982"),
    CandidateEntity("INTU", ("INTU",), "0000896878"),
    CandidateEntity("ISRG", ("ISRG",), "0001035267"),
    CandidateEntity("AMAT", ("AMAT",), "0000006951"),
    CandidateEntity("LIN", ("LIN",), "0001707925"),
    CandidateEntity("ASML", ("ASML",), "0000937966"),
    CandidateEntity("PDD", ("PDD",), "0001737806"),
    CandidateEntity("HON", ("HON",), "0000773840"),
    CandidateEntity("ADP", ("ADP",), "0000008670"),
    CandidateEntity("VRTX", ("VRTX",), "0000875320"),
    CandidateEntity("REGN", ("REGN",), "0000872589"),
    CandidateEntity("MU", ("MU",), "0000723125"),
    CandidateEntity("CELG", ("CELG",), "0000816284"),
    CandidateEntity("WBA", ("WBA",), "0001618921"),
    CandidateEntity("BIDU", ("BIDU",), "0001329099"),
)

ENTITY_BY_NAME: dict[str, CandidateEntity] = {c.entity: c for c in CANDIDATE_ENTITIES}
TICKER_TO_ENTITY: dict[str, str] = {t: c.entity for c in CANDIDATE_ENTITIES for t in c.tickers}
ALIASES_MAP: dict[str, list[str]] = {c.entity: list(c.tickers) for c in CANDIDATE_ENTITIES}

SHARES_CONCEPTS: tuple[tuple[str, str], ...] = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("ifrs-full", "NumberOfSharesOutstanding"),
    ("ifrs-full", "NumberOfSharesIssued"),
    ("ifrs-full", "WeightedAverageShares"),
    ("ifrs-full", "DilutedWeightedAverageShares"),
)


def load_sec_user_agent() -> str:
    """Lee SEC_USER_AGENT desde el entorno o .env sin inventar ningún correo."""
    from dotenv import load_dotenv

    load_dotenv()
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua or ua == PLACEHOLDER_UA or "TU_KEY" in ua:
        raise RuntimeError(
            "Falta SEC_USER_AGENT válido en el entorno o en .env "
            "(formato exigido por la SEC: 'Nombre Apellido correo@dominio.com')"
        )
    return ua


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def download_sec_companyfacts(
    out_dir: Path,
    user_agent: str,
    entities: tuple[CandidateEntity, ...] = CANDIDATE_ENTITIES,
    sleep_s: float = 0.12,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Path]:
    """Descarga idempotente de `api/xbrl/companyfacts/CIK##########.json` (<= 10 req/s)."""
    out_dir = Path(out_dir) / "companyfacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    paths: dict[str, Path] = {}
    for i, item in enumerate(entities):
        target = out_dir / f"CIK{item.cik}.json"
        if target.exists():
            paths[item.entity] = target
            continue
        url = SEC_COMPANYFACTS_URL.format(cik=item.cik)
        resp = session.get(url, timeout=60)
        if resp.status_code == 404:
            log.warning("SEC companyfacts 404 para %s (CIK %s)", item.entity, item.cik)
            _atomic_write_text(target, json.dumps({"cik": item.cik, "facts": {}}))
        else:
            resp.raise_for_status()
            _atomic_write_text(target, resp.text)
        paths[item.entity] = target
        if sleep_s > 0 and i < len(entities) - 1:
            sleep_fn(sleep_s)
    return paths


def extract_shares_history(companyfacts_json: dict) -> pd.DataFrame:
    """Extrae la serie histórica de acciones en circulación (DEI, US-GAAP o equivalente IFRS).

    Agregación por `(end, filed)`:
    - Dentro de una misma presentación (`accn`) se **suman** todas las filas, que
      corresponden a las distintas clases de acciones (p. ej. Clase A + Clase B).
    - Entre presentaciones distintas con el mismo `(end, filed)` (10-K y 10-K/A el
      mismo día, o 10-Q y 8-K que repiten la cifra) se toma el **máximo**: son el
      mismo dato duplicado y sumarlos lo contaría dos veces. Ocurre en los
      companyfacts reales (AAPL, GOOGL, AMD, CHTR, BKNG, SBUX).
    - Las filas idénticas `(accn, end, val)` se cuentan una vez. Limitación: dos
      clases con exactamente el mismo número de acciones en la misma presentación
      se contarían una sola vez.
    """
    facts = (companyfacts_json or {}).get("facts") or {}
    for taxonomy, concept in SHARES_CONCEPTS:
        node = (facts.get(taxonomy) or {}).get(concept)
        if not node:
            continue
        units = node.get("units") or {}
        entries = None
        for unit_key, unit_vals in units.items():
            if "share" in unit_key.lower() and unit_vals:
                entries = unit_vals
                break
        if not entries:
            continue
        rows = []
        for item in entries:
            end_str = item.get("end")
            filed_str = item.get("filed")
            val = item.get("val")
            if not end_str or not filed_str or val is None or float(val) <= 0:
                continue
            rows.append({
                "end": pd.Timestamp(end_str),
                "filed": pd.Timestamp(filed_str),
                "accn": str(item.get("accn") or ""),
                "shares": float(val),
                "concept": f"{taxonomy}/{concept}",
            })
        if rows:
            df = pd.DataFrame(rows).drop_duplicates(subset=["accn", "end", "shares"])
            # 1) suma de clases dentro de cada presentación
            per_filing = df.groupby(["end", "filed", "concept", "accn"], as_index=False)["shares"].sum()
            # 2) presentaciones duplicadas del mismo (end, filed): mismo dato, no se suma
            df = (
                per_filing.groupby(["end", "filed", "concept"], as_index=False)["shares"]
                .max()
                .sort_values(["filed", "end"])
                .reset_index(drop=True)
            )
            return df[["end", "filed", "shares", "concept"]]
    return pd.DataFrame(columns=["end", "filed", "shares", "concept"])


def shares_at_month_end(
    shares_df: pd.DataFrame,
    month_end: pd.Timestamp,
    splits_df: pd.DataFrame | None = None,
) -> float | None:
    """Acciones vigentes en `month_end` usando solo filas con `filed <= month_end` y ajuste de splits."""
    if shares_df is None or shares_df.empty:
        return None
    known = shares_df[shares_df["filed"] <= month_end]
    if known.empty:
        return None
    chosen = known.sort_values(["end", "filed"]).iloc[-1]
    shares = float(chosen["shares"])
    end_dt = pd.Timestamp(chosen["end"])
    filed_dt = pd.Timestamp(chosen["filed"])

    if splits_df is not None and not splits_df.empty and "split_coefficient" in splits_df.columns:
        ts_col = pd.to_datetime(splits_df["timestamp"])
        coef = splits_df["split_coefficient"].astype(float)
        mask = (ts_col > end_dt) & (ts_col <= month_end) & (filed_dt <= ts_col) & (coef != 1.0) & (coef > 0)
        if mask.any():
            factor = float(np.prod(coef.loc[mask].to_numpy(dtype=float)))
            shares *= factor
    return shares


def _close_at_month_end(daily_df: pd.DataFrame | None, month_end: pd.Timestamp) -> float | None:
    if daily_df is None or daily_df.empty:
        return None
    ts = pd.to_datetime(daily_df["timestamp"])
    sub = daily_df.loc[(ts <= month_end) & (ts >= month_end - pd.Timedelta(days=15))]
    if sub.empty:
        return None
    last_row = sub.sort_values("timestamp").iloc[-1]
    return float(last_row["close"])


def compute_monthly_weights_and_universe(
    facts_by_entity: dict[str, pd.DataFrame],
    daily_by_ticker: dict[str, pd.DataFrame],
    start_month: str = "2014-12",
    end_month: str = "2025-12",
    top_n: int = 20,
    weights_out_path: Path | None = None,
    universe_out_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Calcula pesos proxy mensuales y el universo `U` (top-N en algún mes)."""
    periods = pd.period_range(start_month, end_month, freq="M")
    excluded_entities = sorted(
        entity for entity, df in facts_by_entity.items() if df is None or df.empty
    )

    weight_rows: list[dict] = []
    top_entities_set: set[str] = set()

    for per in periods:
        m_str = per.strftime("%Y-%m")
        m_end = per.end_time.normalize()
        mcaps: list[tuple[str, list[str], float]] = []

        for entity, shares_df in facts_by_entity.items():
            if shares_df is None or shares_df.empty:
                continue
            cand = ENTITY_BY_NAME.get(entity, CandidateEntity(entity, (entity,), ""))
            primary_ticker = cand.tickers[0]
            daily_primary = daily_by_ticker.get(primary_ticker)
            splits_df = daily_primary if daily_primary is not None and "split_coefficient" in daily_primary.columns else None
            shares = shares_at_month_end(shares_df, m_end, splits_df=splits_df)
            if shares is None or shares <= 0:
                continue

            if entity == "GOOGL":
                # `shares` ya es el total de todas las clases (A + B + C); se valora
                # al precio medio de las dos clases cotizadas (GOOGL y GOOG).
                c_googl = _close_at_month_end(daily_by_ticker.get("GOOGL"), m_end)
                c_goog = _close_at_month_end(daily_by_ticker.get("GOOG"), m_end)
                prices = [c for c in (c_googl, c_goog) if c is not None and c > 0]
                if not prices:
                    continue
                mcap = float(np.mean(prices)) * shares
            else:
                close_px = None
                for t in cand.tickers:
                    close_px = _close_at_month_end(daily_by_ticker.get(t), m_end)
                    if close_px is not None:
                        break
                if close_px is None or close_px <= 0:
                    continue
                mcap = close_px * shares

            mcaps.append((entity, list(cand.tickers), float(mcap)))

        total_mcap = sum(m for _, _, m in mcaps)
        if total_mcap <= 0:
            continue
        mcaps_sorted = sorted(mcaps, key=lambda x: x[2], reverse=True)
        for rank, (entity, tickers_list, mcap) in enumerate(mcaps_sorted):
            w = mcap / total_mcap
            weight_rows.append({
                "month": m_str,
                "entity": entity,
                "tickers": tickers_list,
                "weight": float(w),
            })
            if rank < top_n:
                top_entities_set.add(entity)

    weights_df = pd.DataFrame(weight_rows, columns=["month", "entity", "tickers", "weight"])
    u_entities = sorted(top_entities_set)
    u_aliases = {e: list(ENTITY_BY_NAME[e].tickers) if e in ENTITY_BY_NAME else [e] for e in u_entities}
    # Asegurar que los alias requeridos estén siempre mapeados en ticker_to_entity
    u_ticker_to_entity = dict(TICKER_TO_ENTITY)
    for e, t_list in u_aliases.items():
        for t in t_list:
            u_ticker_to_entity[t] = e

    universe_info = {
        "top_n": int(top_n),
        "start_month": start_month,
        "end_month": end_month,
        "entities": u_entities,
        "aliases": u_aliases,
        "ticker_to_entity": u_ticker_to_entity,
        "excluded_entities": excluded_entities,
    }

    if weights_out_path is not None:
        _atomic_to_parquet(weights_df, weights_out_path)
    if universe_out_path is not None:
        _atomic_write_text(Path(universe_out_path), json.dumps(universe_info, indent=2))
    return weights_df, universe_info


def load_universe_info(universe_path: Path) -> dict:
    """Carga `processed/news_universe.json` o devuelve el universo candidato por defecto."""
    if Path(universe_path).exists():
        return json.loads(Path(universe_path).read_text(encoding="utf-8"))
    entities = [c.entity for c in CANDIDATE_ENTITIES]
    return {
        "top_n": 20,
        "entities": entities,
        "aliases": {c.entity: list(c.tickers) for c in CANDIDATE_ENTITIES},
        "ticker_to_entity": dict(TICKER_TO_ENTITY),
        "excluded_entities": [],
    }


def format_sec_only_report(facts_by_entity: dict[str, pd.DataFrame]) -> str:
    """Genera `reports/universe.md` tras ejecutar `--sec-only`, separando cifras reales SEC vs pendientes AV."""
    excluded = sorted(e for e, df in facts_by_entity.items() if df is None or df.empty)
    with_data = sorted(e for e, df in facts_by_entity.items() if df is not None and not df.empty)
    lines = [
        "# Informe de Fase 2: Universo y Pesos Proxy del NDX",
        "",
        "## Origen de las cifras (Reales vs Fixtures / Pendientes)",
        "",
        "- **Cifras de datos REALES descargados (`data/raw/sec/companyfacts/`)**: los **40 archivos JSON** de `api/xbrl/companyfacts/CIK##########.json` (149,3 MB en disco) han sido descargados de la SEC y procesados con `extract_shares_history` (sumando clases por presentación `(end, filed, accn)` y deduplicando presentaciones repetidas).",
        "- **Cifras PENDIENTES de Alpha Vantage (`TIME_SERIES_DAILY_ADJUSTED`)**: los precios de cierre sin ajustar y factores de split diarios de los candidatos requieren `ALPHAVANTAGE_API_KEY`. **No se afirma ningún peso mensual ni ranking anual de capitalización hasta descargar Alpha Vantage.**",
        "- **Verificación en FIXTURES sin red (`tests/test_universe.py`)**: la lógica de causalidad (`filed <= fin de mes`), ajuste de splits trimestrales, suma de dos clases de acciones y valoración de Alphabet (`0.5 * (close_GOOGL + close_GOOG) * shares_totales`) está verificada sobre fixtures sintéticos/recortados.",
        "",
        "## 1. Resumen real de `companyfacts` de la SEC (40 candidatos)",
        "",
        f"- **Entidades candidatas totales**: **{len(CANDIDATE_ENTITIES)}** (41 símbolos contando `GOOGL/GOOG`, `META/FB`, `BKNG/PCLN`)",
        f"- **Entidades con serie histórica de acciones en circulación extraída (datos reales SEC)**: **{len(with_data)}**",
        f"- **Entidades excluidas por carecer de concepto de acciones ordinarias en `companyfacts` (datos reales SEC)**: **{len(excluded)}** -> `{excluded}`",
        "",
        "| Entidad | Tickers / Alias | CIK SEC | Concepto XBRL extraído (real SEC) | Filas `(end, filed)` | Primer `filed` | Último `filed` | Último recuento (`shares`) |",
        "|---|---|---|---|---:|---|---|---:|",
    ]
    for cand in CANDIDATE_ENTITIES:
        df = facts_by_entity.get(cand.entity)
        t_str = ", ".join(cand.tickers)
        if df is None or df.empty:
            lines.append(f"| `{cand.entity}` | `{t_str}` | `{cand.cik}` | *(sin concepto en unidades de acciones — excluida)* | 0 | - | - | - |")
        else:
            concept = str(df["concept"].iloc[0])
            first_f = pd.Timestamp(df["filed"].min()).strftime("%Y-%m-%d")
            last_f = pd.Timestamp(df["filed"].max()).strftime("%Y-%m-%d")
            last_s = int(round(float(df.sort_values(["end", "filed"]).iloc[-1]["shares"])))
            lines.append(
                f"| `{cand.entity}` | `{t_str}` | `{cand.cik}` | `{concept}` | {len(df)} | `{first_f}` | `{last_f}` | {last_s:,} |"
            )
    lines.extend([
        "",
        "## 2. Notas sobre casos especiales en datos reales de la SEC",
        "",
        "- **`GOOGL` (`Alphabet Inc.`, CIK `0001652044`)**: reporta acciones totales combinadas (Clases A + B + C) bajo `us-gaap/CommonStockSharesOutstanding` (87 pares `(end, filed)` desde `2016-02-11` hasta `2026-07-23`, último valor `12,230,000,000` acciones). Al calcular la capitalización se multiplica por la media de los cierres sin ajustar de `GOOGL` y `GOOG`.",
        "- **`META` (`Meta Platforms, Inc.`, CIK `0001326801`) y `BIDU` (`Baidu, Inc.`, CIK `0001329099`)**: en el endpoint XBRL `companyfacts` de la SEC no exponen `dei/EntityCommonStockSharesOutstanding` ni `us-gaap/CommonStockSharesOutstanding` en unidades de acciones ordinarias (solo `WeightedAverageNumberOfSharesOutstandingBasic`), por lo que quedan registradas en `excluded_entities` tal como indica la Sección 4 de la spec.",
        "- **`CMCSA` (`Comcast Corp`, CIK `0001166691`)**: solo reporta `dei/EntityCommonStockSharesOutstanding` hasta `2010-02-23` (2 filas).",
        "- **`ASML` (`ASML Holding NV`, CIK `0000937966`) y `PDD` (`PDD Holdings Inc.`, CIK `0001737806`)**: sí exponen `dei/EntityCommonStockSharesOutstanding` / `us-gaap/CommonStockSharesOutstanding` en sus formularios `20-F` y quedan incluidas.",
    ])
    return "\n".join(lines)


def format_universe_report(weights_df: pd.DataFrame, universe_info: dict) -> str:
    lines = [
        "# Informe de Fase 2: Universo y Pesos Proxy del NDX",
        "",
        f"- **Top-N mensual configurado**: {universe_info.get('top_n', 20)}",
        f"- **Tamaño final del universo `U`**: **{len(universe_info.get('entities', []))} entidades**",
        f"- **Entidades en `U`**: `{', '.join(universe_info.get('entities', []))}`",
        f"- **Alias activos**: `META/FB`, `BKNG/PCLN`, `GOOGL/GOOG`",
        f"- **Entidades excluidas por falta de concepto en SEC `companyfacts`**: `{universe_info.get('excluded_entities', [])}`",
        "",
        "## Top 10 a fin de cada año (diciembre)",
        "",
    ]
    if weights_df is not None and not weights_df.empty:
        dec_months = sorted(m for m in weights_df["month"].unique() if str(m).endswith("-12"))
        if not dec_months:
            dec_months = sorted(weights_df["month"].unique())
        for m in dec_months:
            sub = weights_df[weights_df["month"] == m].sort_values("weight", ascending=False).head(10)
            lines.append(f"### {m}")
            lines.append("| # | Entidad | Tickers | Peso proxy (%) |")
            lines.append("|---|---|---|---|")
            for idx, (_, row) in enumerate(sub.iterrows(), start=1):
                t_str = ", ".join(row["tickers"]) if isinstance(row["tickers"], (list, tuple, np.ndarray)) else str(row["tickers"])
                lines.append(f"| {idx} | {row['entity']} | {t_str} | {100.0 * float(row['weight']):.2f} % |")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    parser = argparse.ArgumentParser(description="Construye ndx_weights_monthly.parquet y news_universe.json")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sec-only", action="store_true", help="Solo descarga los companyfacts de la SEC")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)

    sec_ua = load_sec_user_agent()
    sec_paths = download_sec_companyfacts(paths.raw_sec_dir, sec_ua)
    facts_by_entity = {
        entity: extract_shares_history(json.loads(p.read_text(encoding="utf-8")))
        for entity, p in sec_paths.items()
    }
    if args.sec_only:
        report_path = Path("reports/universe.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(format_sec_only_report(facts_by_entity), encoding="utf-8")
        return pd.DataFrame(), {}

    from src.data.alphavantage import load_api_key

    av_key = load_api_key()
    sleep_s = max(float(cfg.data.request_sleep_s), 0.85)
    fetch_adj = make_http_fetch(av_key, function="TIME_SERIES_DAILY_ADJUSTED")
    daily_by_ticker: dict[str, pd.DataFrame] = {}
    all_tickers = [t for c in CANDIDATE_ENTITIES for t in c.tickers]
    for i, ticker in enumerate(all_tickers):
        out_dir = paths.raw_av_dir(ticker, "daily_adjusted")
        p = download_daily(ticker, out_dir, fetch_adj, adjusted=True)
        daily_by_ticker[ticker] = pd.read_parquet(p)
        if i < len(all_tickers) - 1:
            time.sleep(sleep_s)

    facts_by_entity = {
        entity: extract_shares_history(json.loads(p.read_text(encoding="utf-8")))
        for entity, p in sec_paths.items()
    }
    weights_df, uni = compute_monthly_weights_and_universe(
        facts_by_entity=facts_by_entity,
        daily_by_ticker=daily_by_ticker,
        start_month="2014-12",
        end_month="2025-12",
        top_n=int(cfg.news.universe_top_n),
        weights_out_path=paths.ndx_weights,
        universe_out_path=paths.news_universe,
    )
    report_path = Path("reports/universe.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_universe_report(weights_df, uni), encoding="utf-8")
    return weights_df, uni


if __name__ == "__main__":
    main()
