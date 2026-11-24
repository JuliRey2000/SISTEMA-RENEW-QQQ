"""Universo de candidatos del Nasdaq-100 y pesos mensuales proxy (Sección 4 de la spec).

Capitalización mensual = cierre diario sin ajustar a fin de mes (Alpha Vantage) ×
acciones en circulación reportadas a la SEC (`filed <= fin de mes`, sin lookahead),
corrigiendo el desfase de acciones entre la fecha de un split y la siguiente
presentación a la SEC.

Las acciones se toman del dato más vigente entre varios conceptos XBRL (recuento
puntual y, como respaldo, media ponderada del periodo) y caducan a los 18 meses:
un recuento de 2010 no sirve para ponderar 2025.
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
from src.data.alphavantage import AlphaVantageError, download_daily, make_http_fetch

log = logging.getLogger(__name__)
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
PLACEHOLDER_UA = "Nombre Apellido correo@ejemplo.edu"


@dataclass(frozen=True)
class CandidateEntity:
    entity: str
    tickers: tuple[str, ...]
    cik: str
    # CIK de sociedades predecesoras (misma empresa antes de una reorganización); sus
    # companyfacts se fusionan con los del CIK actual.
    historical_ciks: tuple[str, ...] = ()
    # Acciones ordinarias por unidad cotizada (ADS). El precio de Alpha Vantage es por
    # ADS y la SEC informa acciones ordinarias: sin esta razón la capitalización se infla.
    shares_per_listed_unit: float = 1.0


CANDIDATE_ENTITIES: tuple[CandidateEntity, ...] = (
    CandidateEntity("AAPL", ("AAPL",), "0000320193"),
    CandidateEntity("MSFT", ("MSFT",), "0000789019"),
    CandidateEntity("AMZN", ("AMZN",), "0001018724"),
    CandidateEntity("GOOGL", ("GOOGL", "GOOG"), "0001652044", historical_ciks=("0001288776",)),  # Google Inc.
    CandidateEntity("META", ("META", "FB"), "0001326801"),
    CandidateEntity("NVDA", ("NVDA",), "0001045810"),
    CandidateEntity("TSLA", ("TSLA",), "0001318605"),
    # Broadcom Ltd (2016-2018) y Avago Technologies (hasta 2016)
    CandidateEntity("AVGO", ("AVGO",), "0001730168", historical_ciks=("0001649338", "0001441634")),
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
    CandidateEntity("PDD", ("PDD",), "0001737806", shares_per_listed_unit=4.0),  # 1 ADS = 4 acciones clase A
    CandidateEntity("HON", ("HON",), "0000773840"),
    CandidateEntity("ADP", ("ADP",), "0000008670"),
    CandidateEntity("VRTX", ("VRTX",), "0000875320"),
    CandidateEntity("REGN", ("REGN",), "0000872589"),
    CandidateEntity("MU", ("MU",), "0000723125"),
    CandidateEntity("CELG", ("CELG",), "0000816284"),
    CandidateEntity("WBA", ("WBA",), "0001618921", historical_ciks=("0000104207",)),  # Walgreen Co.
    CandidateEntity("BIDU", ("BIDU",), "0001329099"),
)

ENTITY_BY_NAME: dict[str, CandidateEntity] = {c.entity: c for c in CANDIDATE_ENTITIES}
TICKER_TO_ENTITY: dict[str, str] = {t: c.entity for c in CANDIDATE_ENTITIES for t in c.tickers}
ALIASES_MAP: dict[str, list[str]] = {c.entity: list(c.tickers) for c in CANDIDATE_ENTITIES}

# Conceptos de acciones en circulación por orden de preferencia (`prio`). Los puntuales
# (recuento a una fecha) van antes que las medias ponderadas del periodo, que solo sirven
# de respaldo: META, CMCSA, CHTR y REGN dejaron de informar el recuento puntual sin
# dimensión hace años, pero mantienen la media ponderada trimestre a trimestre.
SHARES_CONCEPTS: tuple[tuple[str, str], ...] = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
    ("ifrs-full", "NumberOfSharesOutstanding"),
    ("ifrs-full", "NumberOfSharesIssued"),
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ("ifrs-full", "WeightedAverageShares"),
)
SHARES_COLUMNS = ["end", "filed", "shares", "concept", "prio"]
MIN_SHARES = 1e6            # descarta recuentos de sociedades pantalla previas a una fusión (100, 25.000)
MAX_SHARES_AGE_DAYS = 550   # 18 meses: un dato más antiguo se considera caducado
# Entidades sin las que el universo no tiene sentido: si falta su precio o sus acciones,
# la etapa falla en vez de renormalizar los pesos sin ellas.
REQUIRED_ENTITIES: tuple[str, ...] = ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA")


def price_tickers() -> list[str]:
    """Símbolos cuyo precio diario se pide a Alpha Vantage.

    Solo el ticker vigente de cada entidad (más GOOG): su serie ya cubre la historia
    anterior al cambio de símbolo, y `FB` o `PCLN` ya no cotizan. Los alias antiguos se
    conservan únicamente para emparejar noticias.
    """
    out = [c.tickers[0] for c in CANDIDATE_ENTITIES]
    out.insert(out.index("GOOGL") + 1, "GOOG")
    return out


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
    """Descarga idempotente de `api/xbrl/companyfacts/CIK##########.json` (<= 10 req/s).

    Baja también los CIK históricos de cada entidad; el diccionario devuelto apunta al
    archivo del CIK actual (los históricos se leen con `load_entity_shares`).
    """
    out_dir = Path(out_dir) / "companyfacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
    paths: dict[str, Path] = {}
    jobs = [(item, cik) for item in entities for cik in (item.cik, *item.historical_ciks)]
    for i, (item, cik) in enumerate(jobs):
        target = out_dir / f"CIK{cik}.json"
        if cik == item.cik:
            paths[item.entity] = target
        if target.exists():
            continue
        url = SEC_COMPANYFACTS_URL.format(cik=cik)
        resp = session.get(url, timeout=60)
        if resp.status_code == 404:
            log.warning("SEC companyfacts 404 para %s (CIK %s)", item.entity, cik)
            _atomic_write_text(target, json.dumps({"cik": cik, "facts": {}}))
        else:
            resp.raise_for_status()
            _atomic_write_text(target, resp.text)
        if sleep_s > 0 and i < len(jobs) - 1:
            sleep_fn(sleep_s)
    return paths


def extract_shares_history(companyfacts_json: dict) -> pd.DataFrame:
    """Extrae todas las series de acciones en circulación (DEI, US-GAAP o equivalente IFRS).

    Devuelve una fila por `(end, filed, concepto)` con su prioridad `prio`; la elección
    del dato vigente se hace en `shares_at_month_end`. Antes se devolvía solo el primer
    concepto con alguna fila, aunque llevase años sin actualizarse (CMCSA: 2010).

    Agregación por `(end, filed)` de los conceptos puntuales:
    - Dentro de una misma presentación (`accn`) se **suman** todas las filas, que
      corresponden a las distintas clases de acciones (p. ej. Clase A + Clase B).
    - Entre presentaciones distintas con el mismo `(end, filed)` (10-K y 10-K/A el
      mismo día, o 10-Q y 8-K que repiten la cifra) se toma el **máximo**: son el
      mismo dato duplicado y sumarlos lo contaría dos veces. Ocurre en los
      companyfacts reales (AAPL, GOOGL, AMD, CHTR, BKNG, SBUX).
    - Las filas idénticas `(accn, end, val)` se cuentan una vez. Limitación: dos
      clases con exactamente el mismo número de acciones en la misma presentación
      se contarían una sola vez.

    En las medias ponderadas (hechos con `start`) se toma, por `(end, filed)`, el periodo
    más corto: el trimestre antes que el acumulado del ejercicio.
    """
    facts = (companyfacts_json or {}).get("facts") or {}
    frames: list[pd.DataFrame] = []
    for prio, (taxonomy, concept) in enumerate(SHARES_CONCEPTS):
        node = (facts.get(taxonomy) or {}).get(concept)
        if not node:
            continue
        entries: list[dict] = []
        for unit_key, unit_vals in (node.get("units") or {}).items():
            if unit_key.lower() == "shares" and unit_vals:
                entries = unit_vals
                break
        rows = []
        for item in entries:
            end_str = item.get("end")
            filed_str = item.get("filed")
            val = item.get("val")
            if not end_str or not filed_str or val is None or float(val) < MIN_SHARES:
                continue
            start_str = item.get("start")
            rows.append({
                "end": pd.Timestamp(end_str),
                "filed": pd.Timestamp(filed_str),
                "accn": str(item.get("accn") or ""),
                "shares": float(val),
                "dur": (pd.Timestamp(end_str) - pd.Timestamp(start_str)).days if start_str else -1,
            })
        if not rows:
            continue
        df = pd.DataFrame(rows)
        # Errores de unidad en una presentación (PDD: 5.057.540 en vez de 5.057.540.124)
        df = df[df["shares"] >= 0.005 * float(df["shares"].median())]
        if (df["dur"] >= 0).any():
            agg = df.sort_values("dur").drop_duplicates(["end", "filed"], keep="first")[["end", "filed", "shares"]]
        else:
            df = df.drop_duplicates(subset=["accn", "end", "shares"])
            # 1) suma de clases dentro de cada presentación
            per_filing = df.groupby(["end", "filed", "accn"], as_index=False)["shares"].sum()
            # 2) presentaciones duplicadas del mismo (end, filed): mismo dato, no se suma
            agg = per_filing.groupby(["end", "filed"], as_index=False)["shares"].max()
        agg["concept"] = f"{taxonomy}/{concept}"
        agg["prio"] = prio
        frames.append(agg)
    if not frames:
        return pd.DataFrame(columns=SHARES_COLUMNS)
    out = pd.concat(frames, ignore_index=True).sort_values(["filed", "end", "prio"]).reset_index(drop=True)
    return out[SHARES_COLUMNS]


def load_entity_shares(entity: CandidateEntity, sec_dir: Path) -> pd.DataFrame:
    """Serie de acciones de una entidad uniendo su CIK actual y los históricos."""
    frames = []
    for cik in (entity.cik, *entity.historical_ciks):
        path = Path(sec_dir) / "companyfacts" / f"CIK{cik}.json"
        if not path.exists():
            continue
        df = extract_shares_history(json.loads(path.read_text(encoding="utf-8")))
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=SHARES_COLUMNS)
    return pd.concat(frames, ignore_index=True).sort_values(["filed", "end", "prio"]).reset_index(drop=True)


def shares_at_month_end(
    shares_df: pd.DataFrame,
    month_end: pd.Timestamp,
    splits_df: pd.DataFrame | None = None,
    max_age_days: int = MAX_SHARES_AGE_DAYS,
) -> float | None:
    """Acciones vigentes en `month_end` usando solo filas con `filed <= month_end` y ajuste de splits.

    Entre lo ya presentado se elige el `end` más reciente (vigencia), luego el concepto
    de mayor preferencia y por último la presentación más nueva. Si ese dato tiene más
    de `max_age_days` de antigüedad se devuelve None: es preferible quedarse sin peso
    ese mes que arrastrar un recuento caducado.
    """
    if shares_df is None or shares_df.empty:
        return None
    known = shares_df[shares_df["filed"] <= month_end]
    if known.empty:
        return None
    if "prio" in known.columns:
        chosen = known.sort_values(["end", "prio", "filed"], ascending=[True, False, True]).iloc[-1]
    else:
        chosen = known.sort_values(["end", "filed"]).iloc[-1]
    shares = float(chosen["shares"])
    end_dt = pd.Timestamp(chosen["end"])
    filed_dt = pd.Timestamp(chosen["filed"])
    if (pd.Timestamp(month_end) - end_dt).days > max_age_days:
        return None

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
            shares /= float(cand.shares_per_listed_unit)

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
    # Entidades que no reciben peso ningún mes: sin acciones vigentes en la SEC (p. ej. BIDU,
    # cuyo XBRL acaba en 2010) o sin precio. Antes solo se listaban las de serie vacía.
    excluded_entities = sorted(set(facts_by_entity) - set(weights_df["entity"]))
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


def _shares_coverage(df: pd.DataFrame, start_month: str = "2014-12", end_month: str = "2025-12") -> tuple[int, int]:
    """Meses del rango con dato de acciones vigente y total de meses."""
    periods = pd.period_range(start_month, end_month, freq="M")
    if df is None or df.empty:
        return 0, len(periods)
    covered = sum(shares_at_month_end(df, per.end_time.normalize()) is not None for per in periods)
    return covered, len(periods)


def format_sec_only_report(facts_by_entity: dict[str, pd.DataFrame]) -> str:
    """Genera `reports/universe.md` tras ejecutar `--sec-only`. Todas las cifras salen de los datos."""
    excluded = sorted(e for e, df in facts_by_entity.items() if df is None or df.empty)
    with_data = sorted(e for e, df in facts_by_entity.items() if df is not None and not df.empty)
    n_symbols = sum(len(c.tickers) for c in CANDIDATE_ENTITIES)
    lines = [
        "# Informe de Fase 2: Universo y Pesos Proxy del NDX",
        "",
        "## Origen de las cifras",
        "",
        "- **Acciones en circulación**: `companyfacts` de la SEC ya descargados en `data/raw/sec/companyfacts/` (CIK actual e históricos), procesados con `extract_shares_history` y `shares_at_month_end`.",
        "- **Pesos mensuales**: PENDIENTES. Requieren los precios diarios de Alpha Vantage (`TIME_SERIES_DAILY_ADJUSTED`); este informe no afirma ningún peso ni ranking.",
        "",
        "## 1. Cobertura de acciones por entidad (2014-12 a 2025-12)",
        "",
        f"- **Entidades candidatas**: **{len(CANDIDATE_ENTITIES)}** ({n_symbols} símbolos contando alias)",
        f"- **Con serie de acciones**: **{len(with_data)}**",
        f"- **Excluidas por no tener ningún concepto de acciones utilizable**: **{len(excluded)}** -> `{excluded}`",
        f"- **Regla de vigencia**: se usa el dato con `end` más reciente ya presentado (`filed <= fin de mes`); caduca a los {MAX_SHARES_AGE_DAYS} días.",
        "",
        "| Entidad | Tickers / Alias | CIK (actual + históricos) | Conceptos XBRL usados | Filas | Primer `filed` | Último `filed` | Meses con dato | Último recuento |",
        "|---|---|---|---|---:|---|---|---:|---:|",
    ]
    for cand in CANDIDATE_ENTITIES:
        df = facts_by_entity.get(cand.entity)
        t_str = ", ".join(cand.tickers)
        ciks = ", ".join((cand.cik, *cand.historical_ciks))
        if df is None or df.empty:
            lines.append(f"| `{cand.entity}` | `{t_str}` | `{ciks}` | *(ninguno: excluida)* | 0 | - | - | 0 | - |")
            continue
        concepts = ", ".join(f"`{c.split('/')[1]}`" for c in sorted(df["concept"].unique()))
        first_f = pd.Timestamp(df["filed"].min()).strftime("%Y-%m-%d")
        last_f = pd.Timestamp(df["filed"].max()).strftime("%Y-%m-%d")
        covered, total = _shares_coverage(df)
        last_val = shares_at_month_end(df, pd.Timestamp(df["filed"].max()))
        last_s = f"{int(round(last_val / cand.shares_per_listed_unit)):,}" if last_val else "-"
        lines.append(
            f"| `{cand.entity}` | `{t_str}` | `{ciks}` | {concepts} | {len(df)} | `{first_f}` | `{last_f}` | {covered}/{total} | {last_s} |"
        )
    lines.extend([
        "",
        "## 2. Notas",
        "",
        "- **Respaldo de media ponderada**: cuando el recuento puntual de una empresa lleva más de un trimestre sin actualizarse, se usa `WeightedAverageNumberOfSharesOutstandingBasic` del mismo `companyfacts` (caso de META, CMCSA, CHTR y REGN).",
        "- **Alphabet**: las acciones son el total de las clases A, B y C y se valoran al precio medio de `GOOGL` y `GOOG`.",
        "- **ADS**: el último recuento de la tabla está en unidades cotizadas (PDD: 1 ADS = 4 acciones ordinarias).",
        "- **Entidades sin dato en parte del periodo**: la columna 'Meses con dato' lo muestra; esos meses la entidad no recibe peso.",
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
        f"- **Entidades sin peso en ningún mes (sin acciones vigentes en la SEC o sin precio)**: `{universe_info.get('excluded_entities', [])}`",
        f"- **Símbolos sin precio en Alpha Vantage (no cotizan o no reconocidos)**: `{universe_info.get('tickers_without_prices', {})}`",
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


# Respuestas definitivas de "este símbolo no tiene serie": reintentar no las cambia.
_NO_SERIES_KINDS = ("error", "invalid_inputs", "empty_csv")


def download_candidate_prices(
    tickers: list[str],
    out_dir_for: Callable[[str], Path],
    fetch: Callable[..., str],
    sleep_s: float = 0.85,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Descarga el diario de cada símbolo tolerando los que Alpha Vantage no tiene.

    Un símbolo sin serie (deslistado, no reconocido) se anota y se continúa; antes
    abortaba toda la etapa y, como los demás quedaban en caché, cada reintento moría en
    el mismo símbolo. Si falta el precio de una entidad imprescindible, o la API responde
    con un límite de tasa o un aviso de endpoint premium, se lanza el error: omitir en
    silencio un megacap renormalizaría todos los pesos sin él.
    """
    daily_by_ticker: dict[str, pd.DataFrame] = {}
    without_prices: dict[str, str] = {}
    for ticker in tickers:
        out_dir = Path(out_dir_for(ticker))
        cached = (out_dir / "full.parquet").exists()
        try:
            daily_by_ticker[ticker] = pd.read_parquet(download_daily(ticker, out_dir, fetch, adjusted=True))
        except AlphaVantageError as exc:
            if exc.kind not in _NO_SERIES_KINDS:
                raise
            log.warning("Sin serie diaria para %s: %s", ticker, exc)
            without_prices[ticker] = str(exc)[:200]
        if not cached and sleep_s > 0:
            sleep_fn(sleep_s)
    missing_required = [
        e for e in REQUIRED_ENTITIES
        if not any(t in daily_by_ticker for t in ENTITY_BY_NAME[e].tickers)
    ]
    if missing_required:
        raise RuntimeError(
            f"Sin precio diario para entidades imprescindibles {missing_required}: {without_prices}. "
            "No se escriben pesos ni universo."
        )
    return daily_by_ticker, without_prices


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
    download_sec_companyfacts(paths.raw_sec_dir, sec_ua)
    facts_by_entity = {c.entity: load_entity_shares(c, paths.raw_sec_dir) for c in CANDIDATE_ENTITIES}
    if args.sec_only:
        report_path = Path("reports/universe.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(format_sec_only_report(facts_by_entity), encoding="utf-8")
        return pd.DataFrame(), {}

    without_shares = [e for e in REQUIRED_ENTITIES if facts_by_entity[e].empty]
    if without_shares:
        raise RuntimeError(f"Entidades imprescindibles sin acciones en SEC companyfacts: {without_shares}")

    from src.data.alphavantage import load_api_key

    av_key = load_api_key()
    sleep_s = max(float(cfg.data.request_sleep_s), 0.85)
    fetch_adj = make_http_fetch(av_key, function="TIME_SERIES_DAILY_ADJUSTED")
    daily_by_ticker, without_prices = download_candidate_prices(
        price_tickers(),
        lambda ticker: paths.raw_av_dir(ticker, "daily_adjusted"),
        fetch_adj,
        sleep_s=sleep_s,
    )

    weights_df, uni = compute_monthly_weights_and_universe(
        facts_by_entity=facts_by_entity,
        daily_by_ticker=daily_by_ticker,
        start_month="2014-12",
        end_month="2025-12",
        top_n=int(cfg.news.universe_top_n),
    )
    missing_required = [e for e in REQUIRED_ENTITIES if e not in uni["entities"]]
    if missing_required:
        raise RuntimeError(f"Entidades imprescindibles fuera del universo U: {missing_required}; no se escribe nada")
    uni["tickers_without_prices"] = without_prices
    _atomic_to_parquet(weights_df, paths.ndx_weights)
    _atomic_write_text(paths.news_universe, json.dumps(uni, indent=2))
    report_path = Path("reports/universe.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_universe_report(weights_df, uni), encoding="utf-8")
    return weights_df, uni


if __name__ == "__main__":
    main()
