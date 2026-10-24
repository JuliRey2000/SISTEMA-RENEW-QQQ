# Informe de Fase 7: Corpus Unificado, Alineación Causal (D7) y Calibración del Empalme (`reports/news_overlap.md`)

## Origen de las cifras (Reales vs Fixtures / Pendientes de Alpha Vantage)

- **Fuentes REALES ya disponibles en disco**:
  - `company` (`2014-12` a `2023-12`): **168.449 artículos únicos reales** de **FNSPID** en `data/processed/news_ndx.parquet` y `data/processed/news_company.parquet` (sobre los 40 candidatos).
  - `macro` (`2014-12` a `2025-12`): **63.669 artículos reales** en `data/processed/news_macro.parquet` (**63.488 artículos reales filtrados de NYT Archive API** en `data/raw/nyt/` + **181 documentos reales del FOMC** en `data/raw/fomc/`).
  - `news_all.parquet` parcial (solo fuentes gratuitas): **232.118 registros reales** (`168.449` FNSPID + `63.669` macro).
- **PENDIENTE — Empalme con Alpha Vantage (`2022-03` a `2025-12`) y Embeddings FinBERT en Colab**:
  - `data/processed/news_av.parquet` requiere descargar `NEWS_SENTIMENT` con `ALPHAVANTAGE_API_KEY`.
  - Los embeddings de FinBERT (`cls.npy`, `probs.parquet` y `embeddings_overlap/probs.parquet`) se calcularán en Google Colab con GPU una vez completado el corpus.
  - **No se afirma ninguna correlación real ni cuantil real entre FNSPID y Alpha Vantage hasta descargar `NEWS_SENTIMENT` y ejecutar FinBERT sobre el solape real `2022-03..2023-12`.**
- **Cifras de FIXTURES sin red (Sección 2 abajo)**: todas las cifras numéricas de la Sección 2 (`3 artículos por fuente`, `correlación = 0,9963`, cuantiles `q05..q95`) provienen **exclusivamente del fixture sintético de 3 días (`2022-03-10..2022-03-12`)** del test unitario `tests/test_corpus.py::test_evaluate_overlap_calibration_and_report`.

---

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

- **Estado sobre datos reales**: **PENDIENTE de descarga de Alpha Vantage `NEWS_SENTIMENT` y ejecución de FinBERT en Colab.**

### Verificación funcional sobre FIXTURE sintético (`tests/test_corpus.py`, `2022-03-10..2022-03-12` — NO son datos reales)

| Fuente (FIXTURE) | Artículos en fixture | Media diaria (fixture) | Mediana diaria (fixture) | p90 diario (fixture) |
|---|---:|---:|---:|---:|
| `fnspid` *(fixture)* | 3 | 1.0 | 1.0 | 1.0 |
| `av` *(fixture)* | 3 | 1.0 | 1.0 | 1.0 |

- **Correlación diaria global FinBERT (`p_pos - p_neg`) en FIXTURE**: **0.9963** *(cifra de fixture sintético)*
- **Correlación diaria por ticker (`AAPL`) en FIXTURE**: **0.9963** *(cifra de fixture sintético)*

| Cuantil | `fnspid` (`p_pos - p_neg`, FIXTURE) | `av` (`p_pos - p_neg`, FIXTURE) |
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
   - En `src/features/news_features.py`, además del conteo bruto ponderado/log1p, los conteos se estandarizan mediante el `RollingZScoreScaler` causal del pipeline (`window = 1300` velas $\approx 100$ sesiones) y admiten normalización causal por fuente (`normalize_counts_by_regime`) usando media y desviación rodante dentro de cada régimen de fuente (`ts < 2024-01-01` vs `ts >= 2024-01-01`) para evitar saltos de escala en `switchover_date = 2024-01-01`.
2. **Scores de sentimiento (`p_pos - p_neg`)**:
   - Tanto FNSPID como Alpha Vantage se codifican con el **mismo** modelo congelado (`ProsusAI/finbert`) usando exclusivamente el titular (`text_mode = title`), sin usar `overall_sentiment_score` de Alpha Vantage.
   - Conforme a la Sección 9 de la especificación (**"No la apliques sin dejar las cifras en el informe"**), **no se aplica remapeo por cuantiles a ciegas** antes de disponer de las cifras reales del solape 2022–2023.
