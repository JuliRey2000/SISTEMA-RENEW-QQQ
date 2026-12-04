"""Construcción del corpus unificado (`news_all.parquet`), solape (`news_overlap.parquet`) y calibración (Sección 9).

Reglas:
- `company`: FNSPID con `ts_utc < switchover_date` U AV (`category == "company"`) con `ts_utc >= switchover_date`.
- `macro`: NYT + FOMC (todo el periodo).
- `news_overlap.parquet`: FNSPID y AV (`category == "company"`) en `[overlap_start, switchover_date)` solo para calibración.
- `text`: según `news.text_mode` (`title` o `title + ". " + summary` truncado a `news.max_chars`).
- Columnas: `article_id`, `ts_utc`, `time_known`, `category`, `source`, `symbols`, `entity_weight`, `title`, `summary`, `text`, `url`.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.av_news import sanitize_av_news
from src.data.calendar import NY_TZ
from src.data.fnspid import sanitize_fnspid
from src.data.fomc import build_fomc_dataframe, get_fomc_schedule
from src.data.nyt import normalize_nyt_dir
from src.data.universe import TICKER_TO_ENTITY

log = logging.getLogger(__name__)
# Peso de un artículo `company` cuando no hay ningún peso conocido antes de su mes
# (entidad fuera del universo o anterior al primer mes de pesos).
NO_WEIGHT_FLOOR = 1e-3
# Peso neutro cuando no existe `ndx_weights_monthly.parquet`: todos los artículos pesan igual.
NEUTRAL_WEIGHT = 0.05
CORPUS_COLUMNS = [
    "article_id",
    "ts_utc",
    "time_known",
    "category",
    "source",
    "symbols",
    "entity_weight",
    "title",
    "summary",
    "text",
    "url",
]


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def build_text_column(df: pd.DataFrame, text_mode: str = "title", max_chars: int = 1000) -> pd.Series:
    title = df["title"].fillna("").astype(str).str.strip()
    if text_mode == "title":
        return title.str.slice(0, max_chars)
    if text_mode == "title_summary":
        summary = df["summary"].fillna("").astype(str).str.strip() if "summary" in df.columns else pd.Series("", index=df.index)
        combined = np.where(summary.str.len() > 0, title + ". " + summary, title)
        return pd.Series(combined, index=df.index).str.slice(0, max_chars)
    raise ValueError(f"text_mode desconocido: {text_mode!r}; use 'title' o 'title_summary'")


def lagged_weight_table(weights_df: pd.DataFrame) -> pd.DataFrame:
    """Peso de cada entidad **conocido al empezar** cada mes (índice: mes, columnas: entidad).

    El peso del mes `m` de `ndx_weights_monthly` se calcula con el cierre de fin de `m`,
    posterior a los artículos de ese mes. Por eso la fila `m` de esta tabla contiene el
    peso de `m - 1`, arrastrado hacia delante si falta algún mes. Nunca hacia atrás.
    """
    piv = weights_df.pivot_table(index="month", columns="entity", values="weight", aggfunc="last")
    piv.index = pd.PeriodIndex(piv.index.astype(str), freq="M")
    full = pd.period_range(piv.index.min(), piv.index.max() + 1, freq="M")
    return piv.reindex(full).shift(1).ffill()


def _assign_entity_weights(df: pd.DataFrame, weights_df: pd.DataFrame | None) -> pd.Series:
    """`entity_weight` causal: suma de los pesos del mes anterior de las entidades del artículo."""
    if df.empty:
        return pd.Series(dtype="float32")
    out = pd.Series(1.0, index=df.index, dtype="float64")
    is_company = (df["category"] != "macro").to_numpy()
    if not is_company.any():
        return out.astype("float32")
    if weights_df is None or weights_df.empty:
        out[is_company] = NEUTRAL_WEIGHT
        return out.astype("float32")

    table = lagged_weight_table(weights_df)
    comp = df.loc[is_company]
    # Mes del artículo en Nueva York; después del último mes de la tabla se usa el último peso.
    months = pd.to_datetime(comp["ts_utc"], utc=True).dt.tz_convert(NY_TZ).dt.tz_localize(None).dt.to_period("M")
    months = months.where(months <= table.index.max(), table.index.max())
    syms = comp["symbols"] if "symbols" in comp.columns else pd.Series([[]] * len(comp), index=comp.index)
    exploded = pd.DataFrame({"month": months, "symbol": syms}).explode("symbol").dropna(subset=["symbol"])
    exploded["entity"] = exploded["symbol"].astype(str).map(lambda t: TICKER_TO_ENTITY.get(t, t))
    exploded = exploded.reset_index(names="row").drop_duplicates(["row", "entity"])
    long = table.stack().rename("weight").reset_index()
    long.columns = ["month", "entity", "weight"]
    merged = exploded.merge(long, on=["month", "entity"], how="left")
    w_sum = merged.groupby("row")["weight"].sum(min_count=1)
    weights = w_sum.reindex(comp.index)
    n_floor = int(weights.isna().sum())
    if n_floor:
        log.warning(
            "%d de %d artículos company sin peso conocido antes de su mes; se les asigna %.0e",
            n_floor, len(comp), NO_WEIGHT_FLOOR,
        )
    out[is_company] = weights.fillna(NO_WEIGHT_FLOOR).clip(lower=1e-4).to_numpy()
    return out.astype("float32")


def drop_duplicate_articles(df: pd.DataFrame) -> pd.DataFrame:
    """Quita repeticiones del mismo titular el mismo día con los mismos símbolos (otra URL).

    Ocupan huecos del top-k por vela y cuentan doble en las features `n_*`.
    """
    if df.empty:
        return df
    key = pd.DataFrame({
        "source": df["source"].astype(str),
        "title": df["title"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip(),
        "date": pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(NY_TZ).dt.date,
        "symbols": df["symbols"].map(lambda v: ",".join(sorted(str(x) for x in v)) if isinstance(v, (list, tuple, np.ndarray)) else ""),
    })
    dup = key.duplicated(keep="first").to_numpy()
    if dup.any():
        log.info("Eliminados %d artículos duplicados por (fuente, titular, fecha, símbolos)", int(dup.sum()))
    return df.loc[~dup].reset_index(drop=True)


def _standardize_part(
    df: pd.DataFrame | None,
    default_category: str,
    default_source: str,
    weights_df: pd.DataFrame | None,
    text_mode: str,
    max_chars: int,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=CORPUS_COLUMNS[1:])
    out = df.copy()
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    out["time_known"] = out["time_known"].astype("int8") if "time_known" in out.columns else np.int8(1)
    out["category"] = out["category"].astype(str) if "category" in out.columns else default_category
    out["source"] = out["source"].astype(str) if "source" in out.columns else default_source
    if "symbols" not in out.columns:
        out["symbols"] = [[] for _ in range(len(out))]
    out["title"] = out["title"].fillna("").astype(str) if "title" in out.columns else ""
    out["summary"] = out["summary"].fillna("").astype(str) if "summary" in out.columns else ""
    out["url"] = out["url"].fillna("").astype(str) if "url" in out.columns else ""
    out["text"] = build_text_column(out, text_mode=text_mode, max_chars=max_chars)
    out["entity_weight"] = _assign_entity_weights(out, weights_df)
    return out[CORPUS_COLUMNS[1:]].reset_index(drop=True)


def build_unified_corpus(
    fnspid_df: pd.DataFrame | None,
    av_df: pd.DataFrame | None,
    nyt_df: pd.DataFrame | None,
    fomc_df: pd.DataFrame | None,
    weights_df: pd.DataFrame | None = None,
    switchover_date: str = "2024-01-01",
    overlap_start: str = "2022-03-01",
    text_mode: str = "title",
    max_chars: int = 1000,
    out_company_path: Path | None = None,
    out_macro_path: Path | None = None,
    out_all_path: Path | None = None,
    out_overlap_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye `news_company`, `news_macro`, `news_all` y `news_overlap`."""
    t_switch = pd.Timestamp(switchover_date, tz="UTC")
    t_overlap = pd.Timestamp(overlap_start, tz="UTC")

    fn_std = _standardize_part(fnspid_df, "company", "fnspid", weights_df, text_mode, max_chars)
    av_comp_raw = av_df[av_df["category"] == "company"].copy() if (av_df is not None and not av_df.empty and "category" in av_df.columns) else av_df
    av_std = _standardize_part(av_comp_raw, "company", "av", weights_df, text_mode, max_chars)
    nyt_std = _standardize_part(nyt_df, "macro", "nyt", weights_df, text_mode, max_chars)
    fomc_std = _standardize_part(fomc_df, "macro", "fomc", weights_df, text_mode, max_chars)

    fn_pre = fn_std[fn_std["ts_utc"] < t_switch] if not fn_std.empty else fn_std
    av_post = av_std[av_std["ts_utc"] >= t_switch] if not av_std.empty else av_std

    company_parts = [p for p in (fn_pre, av_post) if not p.empty]
    company_df = pd.concat(company_parts, ignore_index=True) if company_parts else pd.DataFrame(columns=CORPUS_COLUMNS[1:])
    company_df = drop_duplicate_articles(company_df.sort_values("ts_utc", kind="stable").reset_index(drop=True))
    company_df.insert(0, "article_id", np.arange(len(company_df), dtype="int64"))

    macro_parts = [p for p in (nyt_std, fomc_std) if not p.empty]
    macro_df = pd.concat(macro_parts, ignore_index=True) if macro_parts else pd.DataFrame(columns=CORPUS_COLUMNS[1:])
    macro_df = drop_duplicate_articles(macro_df.sort_values("ts_utc", kind="stable").reset_index(drop=True))
    macro_df.insert(0, "article_id", np.arange(len(macro_df), dtype="int64"))

    all_parts = [p.drop(columns=["article_id"]) for p in (company_df, macro_df) if not p.empty]
    news_all = pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame(columns=CORPUS_COLUMNS[1:])
    news_all = news_all.sort_values("ts_utc", kind="stable").reset_index(drop=True)
    news_all.insert(0, "article_id", np.arange(len(news_all), dtype="int64"))

    fn_ov = fn_std[(fn_std["ts_utc"] >= t_overlap) & (fn_std["ts_utc"] < t_switch)] if not fn_std.empty else fn_std
    av_ov = av_std[(av_std["ts_utc"] >= t_overlap) & (av_std["ts_utc"] < t_switch)] if not av_std.empty else av_std
    ov_parts = [p for p in (fn_ov, av_ov) if not p.empty]
    news_overlap = pd.concat(ov_parts, ignore_index=True) if ov_parts else pd.DataFrame(columns=CORPUS_COLUMNS[1:])
    news_overlap = news_overlap.sort_values("ts_utc", kind="stable").reset_index(drop=True)
    news_overlap.insert(0, "article_id", np.arange(len(news_overlap), dtype="int64"))

    if out_company_path is not None:
        _atomic_to_parquet(company_df, out_company_path)
    if out_macro_path is not None:
        _atomic_to_parquet(macro_df, out_macro_path)
    if out_all_path is not None:
        _atomic_to_parquet(news_all, out_all_path)
    if out_overlap_path is not None:
        _atomic_to_parquet(news_overlap, out_overlap_path)

    return news_all, news_overlap


def evaluate_overlap_calibration(overlap_df: pd.DataFrame, probs_df: pd.DataFrame) -> dict:
    """Evalúa el tramo de solape (2022-03 a 2023-12) entre FNSPID y Alpha Vantage."""
    if overlap_df is None or overlap_df.empty or probs_df is None or probs_df.empty:
        return {
            "n_fnspid": 0, "n_av": 0,
            "daily_count_stats": {},
            "global_daily_corr": float("nan"),
            "ticker_daily_corr": {},
            "quantiles_fnspid": {}, "quantiles_av": {},
        }
    m = overlap_df.merge(probs_df[["article_id", "p_pos", "p_neg"]], on="article_id", how="inner")
    m["score"] = m["p_pos"].astype(float) - m["p_neg"].astype(float)
    ts = pd.to_datetime(m["ts_utc"], utc=True)
    # Un artículo solo-fecha (00:00 UTC del día D) convertido a Nueva York cae en D-1:
    # su fecha es la del sello. Sin esto FNSPID del día D se comparaba con AV de D-1.
    date_only = (m["time_known"].to_numpy() == 0) if "time_known" in m.columns else np.zeros(len(m), dtype=bool)
    m["date_et"] = np.where(date_only, ts.dt.date, ts.dt.tz_convert(NY_TZ).dt.date)

    daily_counts = m.groupby(["source", "date_et"]).size().unstack("source", fill_value=0)
    daily_stats: dict[str, dict[str, float]] = {}
    for src in ("fnspid", "av"):
        if src in daily_counts.columns:
            s = daily_counts[src]
            daily_stats[src] = {
                "mean": float(s.mean()),
                "median": float(s.median()),
                "p90": float(np.percentile(s, 90)),
            }

    daily_sent = m.groupby(["date_et", "source"])["score"].mean().unstack("source").dropna()
    if len(daily_sent) > 1 and "fnspid" in daily_sent.columns and "av" in daily_sent.columns:
        s1, s2 = daily_sent["fnspid"].to_numpy(), daily_sent["av"].to_numpy()
        global_corr = float(np.corrcoef(s1, s2)[0, 1]) if np.std(s1) > 0 and np.std(s2) > 0 else 1.0
    else:
        global_corr = float("nan")

    exploded = m[["date_et", "source", "symbols", "score"]].explode("symbols")
    exploded = exploded[exploded["symbols"].notna() & (exploded["symbols"] != "")]
    ticker_corr: dict[str, float] = {}
    for tk, grp in exploded.groupby("symbols"):
        piv = grp.groupby(["date_et", "source"])["score"].mean().unstack("source").dropna()
        if len(piv) > 1 and "fnspid" in piv.columns and "av" in piv.columns:
            a, b = piv["fnspid"].to_numpy(), piv["av"].to_numpy()
            if np.std(a) > 0 and np.std(b) > 0:
                ticker_corr[str(tk)] = float(np.corrcoef(a, b)[0, 1])

    q_levels = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    q_fn = {f"q{int(q * 100):02d}": float(np.quantile(m.loc[m["source"] == "fnspid", "score"], q)) for q in q_levels} if (m["source"] == "fnspid").any() else {}
    q_av = {f"q{int(q * 100):02d}": float(np.quantile(m.loc[m["source"] == "av", "score"], q)) for q in q_levels} if (m["source"] == "av").any() else {}

    return {
        "n_fnspid": int((m["source"] == "fnspid").sum()),
        "n_av": int((m["source"] == "av").sum()),
        "daily_count_stats": daily_stats,
        "global_daily_corr": global_corr,
        "ticker_daily_corr": ticker_corr,
        "quantiles_fnspid": q_fn,
        "quantiles_av": q_av,
    }


def format_overlap_report(cal: dict) -> str:
    lines = [
        "# Informe de Fase 7: Calibración del Empalme FNSPID–Alpha Vantage (`2022-03` a `2023-12`)",
        "",
        f"- **Artículos en solape (`fnspid`)**: **{cal.get('n_fnspid', 0):,}**",
        f"- **Artículos en solape (`av`)**: **{cal.get('n_av', 0):,}**",
        "",
        "## 1. Artículos por día por fuente",
        "",
        "| Fuente | Media diaria | Mediana diaria | p90 diario |",
        "|---|---|---|---|",
    ]
    for src, st in (cal.get("daily_count_stats") or {}).items():
        lines.append(f"| `{src}` | {st['mean']:.1f} | {st['median']:.1f} | {st['p90']:.1f} |")

    lines.extend([
        "",
        "## 2. Correlación del sentimiento diario FinBERT (`p_pos - p_neg`)",
        "",
        f"- **Correlación diaria global FNSPID vs AV**: **{cal.get('global_daily_corr', float('nan')):.4f}**",
        "",
        "| Ticker | Correlación diaria FinBERT |",
        "|---|---|",
    ])
    for tk, c in sorted((cal.get("ticker_daily_corr") or {}).items()):
        lines.append(f"| `{tk}` | {c:.4f} |")

    lines.extend([
        "",
        "## 3. Comparación de distribuciones de score (cuantiles)",
        "",
        "| Cuantil | `fnspid` | `av` |",
        "|---|---|---|",
    ])
    q_fn = cal.get("quantiles_fnspid") or {}
    q_av = cal.get("quantiles_av") or {}
    for qk in sorted(set(q_fn) | set(q_av)):
        lines.append(f"| `{qk}` | {q_fn.get(qk, float('nan')):.4f} | {q_av.get(qk, float('nan')):.4f} |")

    lines.extend([
        "",
        "## 4. Propuesta de normalización",
        "",
        "Estas dos medidas son una **propuesta sin implementar en el pipeline de entrenamiento**; decidir con las cifras de arriba.",
        "",
        "1. **Conteos (`n_*`)**: z-score rodante causal por fuente para absorber el cambio de tasa de cobertura entre FNSPID y Alpha Vantage en `switchover_date`. Existe `normalize_counts_by_regime` en `src/features/news_features.py` (ventana por defecto de 65 velas), pero `src/features/pipeline.py` no la llama.",
        "2. **Scores de sentimiento (`p_pos - p_neg`)**: ambos corpus se codifican con el mismo FinBERT congelado; si los cuantiles del solape difieren, ajustar un mapeo monótono por cuantiles `AV -> FNSPID` estimado solo sobre el solape. No implementado.",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    parser = argparse.ArgumentParser(description="Construye news_all.parquet y news_overlap.parquet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--report", default="reports/news_overlap.md", help="Ruta del informe de solape")
    parser.add_argument(
        "--allow-missing", default="",
        help="Entradas que se aceptan ausentes, separadas por comas: fnspid, av, nyt, fomc, weights o all",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)

    # Cada entrada ausente degradaba el corpus en silencio (sin NYT se pierden ~63.000
    # artículos macro, sin AV quedan 2024-2025 sin noticias de empresa, sin pesos todos
    # los artículos pesan igual). Ahora hay que aceptarlo de forma explícita.
    inputs = {
        "fnspid": paths.news_ndx,
        "av": paths.news_av,
        "nyt": paths.raw_nyt_dir,
        "fomc": paths.raw_fomc_dir,
        "weights": paths.ndx_weights,
    }
    missing = [name for name, path in inputs.items() if not Path(path).exists()]
    allowed = {x.strip() for x in str(args.allow_missing).split(",") if x.strip()}
    not_allowed = [name for name in missing if name not in allowed and "all" not in allowed]
    if not_allowed:
        raise FileNotFoundError(
            f"Faltan entradas del corpus: {[(n, str(inputs[n])) for n in not_allowed]}. "
            f"Ejecuta antes sus etapas o acepta el corpus incompleto con --allow-missing {','.join(not_allowed)}"
        )
    for name in missing:
        log.warning("Corpus SIN la entrada '%s' (%s): resultado incompleto, solo para pruebas", name, inputs[name])

    fn_df = sanitize_fnspid(pd.read_parquet(paths.news_ndx), str(cfg.news.fnspid.end)) if paths.news_ndx.exists() else None
    av_df = pd.read_parquet(paths.news_av) if paths.news_av.exists() else None
    if av_df is not None:
        av_df = sanitize_av_news(
            av_df,
            intraday_time=bool(cfg.news.av.get("intraday_time", False)),
            drop_publishers=list(cfg.news.av.get("drop_publishers", [])),
        )
    nyt_df = (
        normalize_nyt_dir(
            paths.raw_nyt_dir, set(cfg.news.nyt.news_desks), list(cfg.news.nyt.macro_keywords),
            intraday_time=bool(cfg.news.nyt.get("intraday_time", False)),
        )
        if paths.raw_nyt_dir.exists() else None
    )
    fomc_sched = get_fomc_schedule(cfg.news.nyt.start, cfg.news.nyt.end)
    fomc_df = build_fomc_dataframe(fomc_sched, paths.raw_fomc_dir)
    weights_df = pd.read_parquet(paths.ndx_weights) if paths.ndx_weights.exists() else None

    news_all, news_overlap = build_unified_corpus(
        fnspid_df=fn_df,
        av_df=av_df,
        nyt_df=nyt_df,
        fomc_df=fomc_df,
        weights_df=weights_df,
        switchover_date=str(cfg.news.switchover_date),
        overlap_start=str(cfg.news.overlap_start),
        text_mode=str(cfg.news.text_mode),
        max_chars=int(cfg.news.max_chars),
        out_company_path=paths.news_company,
        out_macro_path=paths.news_macro,
        out_all_path=paths.news_all,
        out_overlap_path=paths.news_overlap,
    )
    probs_ov_path = paths.emb_overlap_dir / "probs.parquet"
    if args.report and probs_ov_path.exists():
        probs_ov = pd.read_parquet(probs_ov_path)
        cal = evaluate_overlap_calibration(news_overlap, probs_ov)
        rep = Path(args.report)
        rep.parent.mkdir(parents=True, exist_ok=True)
        rep.write_text(format_overlap_report(cal), encoding="utf-8")
    return news_all, news_overlap


if __name__ == "__main__":
    main()
