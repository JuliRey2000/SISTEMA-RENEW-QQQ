# Informe de Fase 3: Auditoría de FNSPID (2014-12 a 2023-12)

Fecha: 2026-10-23

> **Estado de ejecución:**
> El corpus crudo de FNSPID (`Zihan1004/FNSPID`, `Stock_news/nasdaq_exteral_data.csv`, ~22 GB) se procesa por chunks en el entorno con almacenamiento efímero/Colab (`python -m src.data.fnspid --config configs/colab.yaml`), el cual invoca automáticamente `format_fnspid_audit_report(news)` y sobreescribe este informe con el recuento completo sobre `processed/news_ndx.parquet`.

## 1. Cambios implementados y verificados con TDD (`tests/test_fnspid.py`)

1. **Filtro sobre el universo `U` (con alias)**:
   - `load_universe_tickers(paths.news_universe)` carga los símbolos de `U` y sus alias (`FB`, `PCLN`, `GOOG`) en lugar de la antigua lista estática de 150 tickers.
2. **Ventana temporal (`2014-12-01` a `2023-12-31`)**:
   - Respeta `news.fnspid.start` (`2014-12-01`, calentamiento para el primer día de 2015) y `news.fnspid.end` (`2023-12-31`).
3. **Auditoría de longitud de cuerpo (`Article`) y separación de `text`**:
   - Lee la columna `Article` únicamente para registrar su longitud en caracteres (`article_len`) para la auditoría, sin conservar el cuerpo en el parquet ni pasarlo a FinBERT.
   - Añade las columnas `source = "fnspid"`, `category = "company"`, `title` (= `Article_title`) y `summary` (= `Lsa_summary`). El campo `text` se construye en la Fase 7 según `news.text_mode`.
4. **Secciones generadas automáticamente por `format_fnspid_audit_report`**:
   - Artículos únicos por año y porcentaje con `time_known = 1`.
   - Tabla cruzada de artículos únicos por ticker de `U` y año.
   - Histograma por hora ET (`00:00` a `23:00`) sobre artículos con `time_known = 1`.
   - Top 15 publishers por año con su porcentaje de `time_known = 1`.
   - Mediana y percentil 90 de artículos por día y fecha del último artículo (`max(ts_utc)`).

