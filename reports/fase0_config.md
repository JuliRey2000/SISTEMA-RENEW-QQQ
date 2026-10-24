# Informe de Fase 0: Configuración y Rutas

Fecha: 2026-10-23

## Origen de las cifras (Reales vs Fixtures)

- **Datos REALES en disco**: el archivo de referencia `data/processed/qqq_30min_databento.parquet` (**874.788 bytes**, 24.969 velas reales de `XNAS.ITCH` entre `2018-05-01` y `2025-12-31`) y su `.meta.json` (**68 bytes**) son artefactos reales generados previamente desde Databento.
- **Parámetros de configuración**: los valores de pliegues, topes `k_*`, fechas y `request_sleep_s` son constantes deterministas de `configs/default.yaml` y `configs/smoke.yaml`.
- **Alpha Vantage**: **no se afirma ningún resultado de Alpha Vantage** en esta fase (`ALPHAVANTAGE_API_KEY` pendiente de activación).

## Cambios realizados

1. **`configs/default.yaml`**:
   - Proveedor por defecto cambiado a `alphavantage`, `symbol: QQQ`, `test_symbol: null`.
   - Rango ampliado con calentamiento desde `start: "2014-01-01"`, `sample_start: "2015-01-01"` y `end: "2025-12-31"`.
   - Añadido `intraday_intervals: [1min, 30min]` y `request_sleep_s: 0.85` (<= 75 req/min).
   - Sección `news` ampliada con `text_mode: title`, `switchover_date: "2024-01-01"`, `overlap_start: "2022-03-01"`, `categories: [company, macro]`, topes por segmento (`k_company_in: 8`, `k_company_off: 32`, `k_macro_in: 4`, `k_macro_off: 16`), subsecciones `fnspid`, `av`, `nyt` y `universe_top_n: 20`.
   - Validación cruzada ajustada a `cv.n_folds: 7` (2019..2025) con `test_start: "2019-01-01"`.
2. **`configs/smoke.yaml`**:
   - Añadidos `sample_start: "2021-01-04"` y topes pequeños para los 4 segmentos (`k_company_in: 2`, `k_company_off: 4`, `k_macro_in: 2`, `k_macro_off: 4`).
3. **`src/config.py` (`DataPaths`)**:
   - Añadidos `raw_av_dir(asset, interval)`, `raw_av_news_dir`, `raw_nyt_dir`, `raw_fomc_dir`, `raw_sec_dir`, `raw_fred_dir`.
   - Añadidos `news_company`, `news_macro`, `news_all`, `news_av`, `news_overlap`, `emb_overlap_dir`, `events`, `ndx_weights`, `news_universe` y `processed_ohlcv_databento`.
   - Se preservan intactas las rutas de Databento (`raw/qqq_1m/`, `raw/qqq_30min/`).
4. **Respaldo de referencia Databento (dato real)**:
   - `data/processed/qqq_30min.parquet` preservado en `data/processed/qqq_30min_databento.parquet` (874.788 bytes) junto con `data/processed/qqq_30min_databento.meta.json`.
5. **`.env.example`**:
   - Añadidas las variables `ALPHAVANTAGE_API_KEY`, `NYT_API_KEY`, `FRED_API_KEY` y `SEC_USER_AGENT`.
