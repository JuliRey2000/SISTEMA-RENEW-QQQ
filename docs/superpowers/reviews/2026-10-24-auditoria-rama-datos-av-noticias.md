# Auditoría de la rama `feat/datos-av-noticias` (fases 0–9)

Fecha: 2026-10-24
Base: `main...35abadd` (12 commits, ~6.000 líneas). Spec: `docs/superpowers/specs/2026-10-23-alpha-vantage-qqq-y-noticias.md`.
Estado al auditar: 150 tests en verde; `python -m src.train --config configs/smoke.yaml` en 11 s.

Veredicto: hacen falta cambios. Los bloqueantes B1–B5 deben resolverse **antes de activar Alpha Vantage Premium**.

## Bloqueantes

### B1. `classify_response` aborta descargas válidas de `NEWS_SENTIMENT`
- `src/data/alphavantage.py` (`classify_response`) busca palabras clave ("premium plan", "per minute", "rate limit"…) en todo el JSON, incluidos titulares y resúmenes.
- Reproducido: un feed con "Netflix raises price of its Premium plan" → `premium_endpoint`; `src/data/av_news.py` (`make_av_news_fetch`) lanza `RuntimeError`.
- Arreglo: si el payload tiene `feed`, es válido; analizar solo las claves `Note`, `Information` y `Error Message`. No persistir respuestas sin `feed` (hoy se guardan y nunca se reintentan).

### B2. Los 92 comunicados del FOMC tienen texto de relleno
- `src/data/fomc.py` (`parse_fomc_document_html`): el regex `<div id="article">(.*?)</div>` no captura texto en el HTML real, así que entra el fallback "The Federal Reserve Board released the FOMC monetary policy decision statement on YYYY-MM-DD.".
- Las actas sí tienen texto (mediana 54k caracteres), pero su primera oración es fórmula fija ("A joint meeting of the Federal Open Market Committee…"), inútil con `text_mode: title`.
- `reports/macro_news.md` afirma 181 documentos reales: falso para los comunicados.
- Arreglo: parser robusto (p. ej. con un parser HTML real); título = primera oración sustantiva, saltando las fórmulas fijas; test con un HTML real recortado.

### B3. Acciones en circulación (universo) incorrectas
- `extract_shares_history` usa el primer concepto XBRL que tenga datos, aunque estén obsoletos:
  - CHTR: 270,9 M (2016) usado hasta 2025; el valor real ronda 120 M → capitalización ×2,25.
  - CMCSA: dato de 2010. REGN: dato de 2012.
  - META y BIDU excluidas.
  - Alphabet sin datos antes de 2016-02 (Google Inc. tenía otro CIK, 0001288776); AVGO sin datos antes de 2018-06 (CIK anterior). Esto afecta también a `EARNINGS_*` en `events.parquet`.
- En los companyfacts ya descargados existe `us-gaap/WeightedAverageNumberOfSharesOutstandingBasic` con serie completa para META, CMCSA, CHTR y REGN.
- Arreglo: elegir el concepto por cobertura y vigencia, con respaldo en ese concepto ponderado; tope de antigüedad (~15 meses); CIK históricos para Alphabet y AVGO.

### B4. `entity_weight` con lookahead
- `src/data/corpus.py` (`_assign_entity_weights`) usa el peso del **mismo mes** del artículo, calculado con el cierre de fin de ese mes. Debe usar el mes anterior.
- El fallback `fallback_by_entity` promedia todos los meses, incluidos los de test.

### B5. (Riesgo, sin verificar contra la API) El universo puede abortar a mitad
- `src/data/universe.py` (`main`) llama a `download_daily` para FB, PCLN y CELG, que ya no cotizan. Si AV responde con error, `download_daily` lanza una excepción y se detiene todo.
- Arreglo: try/except por ticker, registrar los que falten en el informe.

## Decisiones de diseño pendientes (las decide el usuario)

- D-a. Cambio de régimen en `company_*`: FNSPID trae `00:00:00 UTC` en el 99,7 % de las filas (comprobado en el CSV crudo; es un rasgo de los datos). Con D7, `company_in` queda casi vacío en 2015–2023 y se llena en 2024–2025 con AV. `known_frac_company_*` pasa de ~0 a 1 en el empalme: indicador perfecto de fuente en los pliegues de test 2024 y 2025. Opciones: reducir AV a solo fecha (al menos como ablación) o eliminar esas features.
- D-b. Huecos de FNSPID (`nasdaq_exteral_data.csv`) en los pesos pesados: AAPL 0 artículos en 2015–2019, MSFT 0 hasta 2022, AMZN casi 0, FB 432 en total. Revisar si `All_external.csv` del mismo repositorio los cubre.

## Menores

- M1. Se borraron docstrings y comentarios de causalidad que venían de commits de corrección anteriores: comentario de `fused[:, -1]` y docstring de `forward` en `src/models/hybrid.py`; docstring de módulo, `fingerprint` y `resolve_ffd` en `src/train.py`; docstring anti-lookahead de `prepare_test_asset_fold` en `src/features/pipeline.py`; docstring de módulo (WGAN-GP, nota de cuDNN) en `src/models/timegan.py`; `check_row_is_article_id` en `src/data/embeddings.py`; `resolve_emb_path` en `src/data/synthetic.py`; justificación de `MIN_PROBS_COVERAGE` en `src/features/news_features.py`; comentarios en `src/models/trainer.py`. Restaurar desde `main`.
- M2. AV news: una ventana de 1 día con 1.000 artículos se guarda truncada sin aviso.
- M3. `normalize_counts_by_regime` no está conectado (correcto según la spec), pero `reports/news_overlap.md` dice ventana 1300 y el código usa 65.
- M4. NYT: ~7.400 artículos agrupados a las 05:00 ET (edición impresa) sin cuantificar, como pedía la spec.
- M5. FRED da 13 publicaciones de CPI al año; 8-K ítem 2.02 da 8 eventos al año para TSLA (probablemente no todos son resultados trimestrales).
- M6. Los 55.972 artículos de FNSPID del solape se codifican dos veces con FinBERT (`news_all` y `news_overlap`).

## Lo que está bien

- D7 correcto (distingue medianoche UTC de medianoche ET; sin fuga), con test explícito.
- Informes que separan cifras reales de las de fixtures.
- Invariante `article_id = arange` en `news_all` y `news_overlap`.
- S = 4 segmentos, `gamma · log(w)` y proyección por segmento en el GAN, correctos.
- Descargas idempotentes con escritura atómica.
