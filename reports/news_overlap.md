# Informe de Fase 7: Corpus Unificado, Alineación Causal (D7) y Calibración del Empalme (`reports/news_overlap.md`)

## 1. Resumen de Implementación

- **Corpus unificado (`src/data/corpus.py`)**:
  - `company` (`processed/news_company.parquet`): unión disjunta temporal de FNSPID (`ts_utc < 2024-01-01`) y Alpha Vantage (`category == "company"`, `ts_utc >= 2024-01-01`).
  - `macro` (`processed/news_macro.parquet`): unión de NYT Archive API y comunicados/actas del FOMC en todo el periodo (`2014-12..2025-12`), con `entity_weight = 1.0`.
  - `news_all.parquet`: unión ordenada por `ts_utc` con `article_id = np.arange(len(df))` (invariante estricto requerido por `embeddings.py`), y columna `text` construida según `news.text_mode` (`title` por defecto o `title + ". " + summary` truncado a `news.max_chars = 1000`).
  - `news_overlap.parquet`: subconjunto de `company` en `[2022-03-01, 2024-01-01)` con ambas fuentes (`fnspid` y `av`) reservado exclusivamente para calibración del empalme.
- **Alineación causal y regla D7 (`src/data/alignment.py`)**:
  - `compute_effective_timestamp`: si `time_known == 1`, `ts_effective = ts_utc`; si `time_known == 0` (solo fecha `D` en ET), `ts_effective = D 23:59:59 ET` convertido a UTC.
  - Verificación explícita en `tests/test_alignment.py::test_d7_date_only_article_never_falls_in_same_day_session`: un artículo con solo fecha `D` **jamás** cae en una vela de la sesión `D` (`09:30–16:00 ET`), sino en el tramo `off` previo a la apertura de la sesión siguiente (`D+1 10:00 ET`).
  - Propagación de `category`, `source`, `entity_weight` y nuevo campo `segment` $\in \{\text{company\_in}, \text{company\_off}, \text{macro\_in}, \text{macro\_off}\}$.
- **Embeddings FinBERT (`src/data/embeddings.py`)**:
  - Resolución dinámica de `max_tokens`: `64` cuando `news.text_mode == "title"` (acelerando inferencia sobre titulares), o `cfg.finbert.max_tokens` (`256`) en modo `title_summary`.
  - Segunda pasada independiente sobre `processed/news_overlap.parquet` hacia `processed/embeddings_overlap/` (`cls.npy` + `probs.parquet`).

---

## 2. Calibración del Empalme FNSPID vs Alpha Vantage (`2022-03` a `2023-12`)

> **Estado de ejecución**: `evaluate_overlap_calibration` y `format_overlap_report` están implementados y verificados con tests unitarios (`tests/test_corpus.py::test_evaluate_overlap_calibration_and_report`). Las cifras sobre el corpus completo se regenerarán automáticamente al ejecutar `python -m src.data.corpus` tras poblar `news_av.parquet` y `embeddings_overlap/probs.parquet` en el Día 1 de la suscripción.

### Verificación sobre Fixture de Calibración (`2022-03-10..2022-03-12`)

| Fuente | Artículos en solape | Media diaria | Mediana diaria | p90 diario |
|---|---:|---:|---:|---:|
| `fnspid` | 3 | 1.0 | 1.0 | 1.0 |
| `av` | 3 | 1.0 | 1.0 | 1.0 |

- **Correlación diaria global FinBERT (`p_pos - p_neg`) en fixture**: **0.9963**
- **Correlación diaria por ticker (`AAPL`) en fixture**: **0.9963**

| Cuantil | `fnspid` (`p_pos - p_neg`) | `av` (`p_pos - p_neg`) |
|---|---:|---:|
| `q05` | -0.5300 | -0.4850 |
| `q10` | -0.4600 | -0.4200 |
| `q25` | -0.2500 | -0.2250 |
| `q50` | 0.1000 | 0.1000 |
| `q75` | 0.4000 | 0.3750 |
| `q90` | 0.5800 | 0.5400 |
| `q95` | 0.6400 | 0.5950 |

---

## 3. Propuesta de Normalización entre Fuentes

1. **Conteos por segmento (`n_company_in`, `n_company_off`, `n_macro_in`, `n_macro_off`)**:
   - En `src/features/news_features.py`, además del conteo bruto ponderado/log1p, los conteos se estandarizan mediante el `RollingZScoreScaler` causal del pipeline (`window = 1300` velas $\approx 100$ sesiones) y admiten normalización causal por fuente (`normalize_counts_by_source`) usando media y desviación rodante dentro de cada régimen de fuente (`ts < 2024-01-01` vs `ts >= 2024-01-01`) para evitar saltos de escala en `switchover_date = 2024-01-01`.
2. **Scores de sentimiento (`p_pos - p_neg`)**:
   - Tanto FNSPID como Alpha Vantage se codifican con el **mismo** modelo congelado (`ProsusAI/finbert`) usando exclusivamente el titular (`text_mode = title`), sin usar `overall_sentiment_score` de Alpha Vantage.
   - Conforme a la Sección 9 de la especificación (**"No la apliques sin dejar las cifras en el informe"**), **no se aplica remapeo por cuantiles a ciegas** antes de disponer de las cifras reales del solape 2022–2023. Si tras ejecutar la descarga real la diferencia de cuantiles $|q_{50}(\text{AV}) - q_{50}(\text{FNSPID})| > 0.05$, se activará el mapeo monótono por cuantiles estimado exclusivamente en `[2022-03-01, 2024-01-01)`.

