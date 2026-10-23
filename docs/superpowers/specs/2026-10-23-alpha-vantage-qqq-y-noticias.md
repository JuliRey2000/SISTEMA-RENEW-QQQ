# Estandarización de QQQ con Alpha Vantage y ampliación de noticias a 2015–2025

Fecha: 2026-10-23
Estado: aprobado por el usuario para implementación.
Alcance: capa de datos y su integración mínima en features, dataset, rama de texto y GAN.
Fuera de alcance: rediseño de targets a horizonte diario, generador de escenarios a 20 días y features overnight de NQ (irán en una spec posterior). No cambies hiperparámetros del modelo.

## 0. Contexto y decisiones cerradas

La tesis cubre **2015–2025** (antes se recortó a 2023 por falta de datos). Decisiones ya tomadas; no las reabras:

| ID | Decisión |
|---|---|
| D1 | Periodo de modelado `2015-01-01` a `2025-12-31`. Se descarga calentamiento desde `2014-01-01` (precios) y `2014-12-01` (noticias) para que indicadores, FFD y ventanas de texto estén completos el primer día de 2015. Las muestras de entrenamiento y test empiezan en `data.sample_start = 2015-01-01`. |
| D2 | **Precios de QQQ solo de Alpha Vantage** (velas de 1 min y 30 min, `adjusted=true`, `extended_hours=false`) para todo el periodo. Se entrena **y** evalúa sobre QQQ (`data.test_symbol: null`). El código de NQ/Databento y `src/data/rolls.py` se conservan intactos pero no se usan en el flujo por defecto. |
| D3 | Noticias en dos **categorías**: `company` (empresas de mayor peso del NDX) y `macro` (economía, política monetaria y fiscal, mercados). Más un **calendario de eventos** sin texto (FOMC, CPI, empleo, PPI, resultados de megacaps). |
| D4 | Fuente `company`: FNSPID hasta `2023-12-31` y Alpha Vantage `NEWS_SENTIMENT` desde `2024-01-01`. El tramo de solape `2022-03-01`–`2023-12-31` se descarga de ambas fuentes **solo para calibración**, no para entrenar con duplicados. |
| D5 | Fuente `macro`: NYT Archive API (una sola fuente 2014-12 a 2025-12) más comunicados y actas del FOMC. Los topics macro de Alpha Vantage se descargan y guardan pero no se usan por defecto (solo ablación). |
| D6 | Texto que entra a FinBERT: **solo el titular** (`news.text_mode: title`). Los resúmenes se guardan para ablación (`title_summary`). |
| D7 | Artículos sin hora (`time_known = 0`): su timestamp efectivo es el **final del día calendario en hora de Nueva York** (23:59:59 ET de la fecha D). Así caen en la primera vela de la sesión siguiente y nunca en la del mismo día (hoy hay fuga de información futura). |
| D8 | Segmentos de texto: `S = 4` = categoría × horario: `company_in`, `company_off`, `macro_in`, `macro_off`. |
| D9 | Ponderación por peso aproximado en el índice (proxy de capitalización mensual) para el universo `company`. |

Presupuesto: **un mes** de Alpha Vantage Premium (75 req/min, 49,99 USD). Todo lo que use la key premium debe quedar descargado, cacheado y verificado dentro de ese mes. Las demás fuentes son gratuitas.

## 1. Reglas generales de implementación

- TDD: cada módulo nuevo con tests `pytest` **sin red** (fixtures con respuestas JSON/CSV reales recortadas en `tests/fixtures/`). La suite completa y `python -m src.train --config configs/smoke.yaml` deben pasar al final de cada fase.
- Descargas **idempotentes y reanudables**: una respuesta cruda por archivo en `raw/`, nunca se sobreescribe un crudo existente, escritura atómica (`tmp` + `os.replace`), como ya hace `src/data/databento.py`.
- Los crudos nunca se modifican; todo procesamiento escribe en `processed/`.
- Rate limits: Alpha Vantage ≤ 75 req/min (usa `sleep` ≥ 0.85 s y reintento con backoff ante mensajes `Note`/`Information`); NYT según su portal (respeta 429); SEC ≤ 10 req/s con cabecera `User-Agent` leída de `SEC_USER_AGENT` (no inventes ni pongas ningún correo en el código).
- Claves solo desde `.env`: `ALPHAVANTAGE_API_KEY`, `NYT_API_KEY`, `FRED_API_KEY`, `SEC_USER_AGENT`. Añádelas a `.env.example` con valor de ejemplo.
- Comentarios y docstrings en español, identificadores en inglés, mismo estilo que el código existente.
- Cada fase termina con un informe Markdown en `reports/` (crear carpeta) con las cifras que se piden en su sección "Entregar".

## 2. Fase 0: configuración y rutas

### `configs/default.yaml`
```yaml
data:
  provider: alphavantage
  symbol: QQQ
  test_symbol: null
  start: "2014-01-01"          # descarga y calentamiento
  sample_start: "2015-01-01"   # primera vela que puede ser muestra de train/val/test
  end: "2025-12-31"
  interval: 30min
  intraday_intervals: [1min, 30min]
news:
  text_mode: title             # title | title_summary
  switchover_date: "2024-01-01"
  overlap_start: "2022-03-01"
  categories: [company, macro]
  k_company_in: 8
  k_company_off: 32
  k_macro_in: 4
  k_macro_off: 16
  fnspid: {start: "2014-12-01", end: "2023-12-31"}
  av:
    start: "2022-03-01"
    end: "2025-12-31"
    relevance_min: 0.25
    requests_per_min: 75
    topics: [economy_monetary, economy_macro, economy_fiscal, financial_markets, technology, earnings]
  nyt:
    start: "2014-12-01"
    end: "2025-12-31"
    news_desks: [Business, BusinessDay, Business Day, Financial, Economy, DealBook, Technology, Washington, Politics]
    macro_keywords: [fed, federal reserve, interest rate, inflation, cpi, jobs report, payroll, unemployment, recession, gdp, treasury, yield, tariff, trade war, stimulus, debt ceiling, shutdown, stock market, wall street, nasdaq]
  universe_top_n: 20           # top-N por peso proxy en cada mes
cv:
  n_folds: 7                   # test anual 2019..2025
  test_start: "2019-01-01"
```
Conserva todas las demás claves. Actualiza `configs/smoke.yaml` (bundle sintético con 4 segmentos y `k_*` pequeños) y `configs/colab.yaml` si hace falta.

### `src/config.py` (`DataPaths`)
Añade, sin romper las existentes:
- `raw_av_dir(asset, interval)` → `raw/av/{asset}_{interval}/` (p. ej. `raw/av/qqq_1min/`). **No reutilices `raw/qqq_1m/` ni `raw/qqq_30min/`: contienen Databento.**
- `raw_av_news_dir` → `raw/av_news/`; `raw_nyt_dir` → `raw/nyt/`; `raw_fomc_dir` → `raw/fomc/`; `raw_sec_dir` → `raw/sec/`; `raw_fred_dir` → `raw/fred/`.
- `news_company`, `news_macro`, `news_all` → `processed/news_{company,macro,all}.parquet`.
- `events` → `processed/events.parquet`; `ndx_weights` → `processed/ndx_weights_monthly.parquet`; `news_universe` → `processed/news_universe.json`.
- `processed_ohlcv_for("qqq")` sigue siendo `processed/qqq_30min.parquet`, ahora construido desde Alpha Vantage. Antes de regenerarlo, renombra el actual a `processed/qqq_30min_databento.parquet` (y su `.meta.json`) para conservarlo como referencia de validación.

## 3. Fase 1: precios de QQQ desde Alpha Vantage

### `src/data/alphavantage.py`
- Parametriza `make_http_fetch` por `interval` y `function`; `download_range` recibe `out_dir` explícito.
- CLI: `--interval {1min,30min,daily}`; por defecto descarga ambos intervalos de `data.intraday_intervals` para `data.symbol`, de `data.start` a `data.end` (2014-01 a 2025-12 = 144 meses por intervalo).
- `daily`: una llamada `TIME_SERIES_DAILY_ADJUSTED` con `outputsize=full` guardada en `raw/av/qqq_daily/full.parquet` (incluye dividendos y factores de split para auditoría).
- Mantén `classify_response` y amplíalo para el mensaje de función premium y los `Information`/`Note` de límite.

### 1 min → 30 min
- Detecta la etiqueta de la vela de 1 min con la misma lógica de `detect_bar_label` (primera vela típica 09:30 → `start`; 09:31 → `end`). Normaliza a esquema de Databento 1m (`ts_event` UTC al **inicio** del minuto) y reutiliza `resample_1m_to_30m` de `src/data/databento.py` para generar `raw/av/qqq_30min_from_1m/`.
- `src/data/ohlcv_loader.py`: añade `--source {av_1m,av_30m}`; por defecto construye `processed/qqq_30min.parquet` desde `av_1m` agregado y escribe en `.meta.json` `{"bar_label": ..., "provider": "alphavantage", "source": "av_1m"}`.

### Validación obligatoria (`reports/qqq_av_validation.md`)
1. Sesiones 2014–2025 frente al calendario NYSE: ninguna sesión faltante; velas imputadas < 0,5 %; lista de sesiones con > 3 velas imputadas.
2. 30 min agregado desde 1 min vs 30 min directo de Alpha Vantage: correlación de retornos > 0,999 y diferencia mediana < 0,5 pb.
3. Alpha Vantage vs `processed/qqq_30min_databento.parquet` (2018-05 a 2025-12): correlación de retornos de 30 min > 0,99; la razón de precios debe ser escalonada solo en fechas de dividendo (es el ajuste); reporta el volumen medio de ambas fuentes (el de Databento `XNAS.ITCH` debería ser menor).
4. Cierres diarios de 1 min vs `TIME_SERIES_DAILY_ADJUSTED`.

## 4. Fase 2: universo y pesos proxy del NDX

Nuevo `src/data/universe.py`.

- Candidatos (lista explícita, no la de 150 tickers): `AAPL, MSFT, AMZN, GOOGL, GOOG, META (FB antes de 2022-06), NVDA, TSLA, AVGO, COST, NFLX, ADBE, PEP, CSCO, INTC, CMCSA, AMD, QCOM, TXN, TMUS, AMGN, PYPL, GILD, CHTR, BKNG (PCLN), SBUX, MDLZ, INTU, ISRG, AMAT, LIN, ASML, PDD, HON, ADP, VRTX, REGN, MU, CELG, WBA, BIDU`.
- Capitalización mensual = precio de cierre **sin ajustar** a fin de mes (Alpha Vantage `TIME_SERIES_DAILY`) × acciones en circulación (SEC `api/xbrl/companyfacts`, concepto `dei/EntityCommonStockSharesOutstanding`, usando solo valores con `filed` ≤ fin de mes, sin mirar al futuro). GOOGL+GOOG se suman como una entidad.
- **Splits:** entre la fecha de un split y la siguiente presentación a la SEC, multiplica las acciones por el factor de split (de `TIME_SERIES_DAILY_ADJUSTED`). Si no se corrige, AAPL 2020, NVDA 2021/2024, TSLA 2020/2022, AMZN/GOOGL 2022 y AVGO 2024 quedan mal durante un trimestre.
- ADRs o empresas sin dato en `companyfacts` (ASML, PDD, BIDU…): intenta el concepto IFRS equivalente; si no existe, exclúyelas y documéntalo.
- Peso proxy = capitalización / suma de capitalizaciones de los candidatos con dato ese mes. `processed/ndx_weights_monthly.parquet` (`month, entity, tickers, weight`).
- Universo `U` = entidades que estuvieron en el top `universe_top_n` algún mes de 2014-12 a 2025-12 → `processed/news_universe.json` (con alias: FB/META, PCLN/BKNG, GOOG/GOOGL).

Entregar (`reports/universe.md`): top 10 a fin de cada año con sus pesos y lista final de `U`.

## 5. Fase 3: FNSPID (2014-12 a 2023-12)

`src/data/fnspid.py`:
- Lee también `Article` (no lo uses para FinBERT; guarda solo su longitud en caracteres para la auditoría).
- Filtra a los tickers de `U` (con alias), no a la lista de 150.
- Columnas de salida añadidas: `source="fnspid"`, `category="company"`, `summary` (= `Lsa_summary`), `title`. El campo `text` se construye en la Fase 7, no aquí.
- Respeta `news.fnspid.start/end`.

Entregar (`reports/fnspid_audit.md`, usando la celda existente de `notebooks/exploration.ipynb` como base): artículos únicos por año y por ticker de `U`; porcentaje con `time_known` por año; histograma por hora ET (en tabla); top 15 publishers por año; artículos por día (mediana, p90); fecha del último artículo.

## 6. Fase 4: Alpha Vantage `NEWS_SENTIMENT`

Nuevo `src/data/av_news.py`.

- **Sonda (lo primero tras pagar):** `--probe` hace `tickers=AAPL&time_from=20150101T0000&sort=EARLIEST&limit=50` y lo mismo con `topics=economy_monetary`; registra la fecha más antigua en `reports/av_news_probe.md`. Si la cobertura empieza antes de 2022-03, **para y avisa**: cambia D4.
- **Descarga por ticker** de `U` (con alias) y **por topic** de `news.av.topics`, ventanas mensuales de `news.av.start` a `news.av.end`, `sort=EARLIEST`, `limit=1000`. Si una ventana devuelve 1000 elementos, pártela por la mitad recursivamente hasta < 1000 o hasta una ventana de 1 día. Crudo JSON por ventana: `raw/av_news/{ticker|topic}/{YYYYMMDDTHHMM}_{YYYYMMDDTHHMM}.json`.
- **Normalización** → `processed/news_av.parquet`: deduplica por URL; `ts_utc` desde `time_published` (formato `YYYYMMDDTHHMMSS`, que se asume UTC; **verifica** con 5 titulares de hora pública conocida y documéntalo); `title`, `summary`, `source`, `source_domain`, `topics` (JSON), `ticker_sentiment` (JSON), `overall_sentiment_score` (se guarda, **no** se usa como feature: FinBERT es el único codificador); `symbols` = tickers de `U` con `relevance_score ≥ news.av.relevance_min`; `category = "company"` si `symbols` no está vacío, si no `"macro_av"` (solo ablación); `time_known = 1`; `source = "av"`.

Entregar: número de llamadas usadas, artículos por mes y ticker (tabla), meses de 2024–2025 sin artículos para algún top 10 (debe ser ninguno).

## 7. Fase 5: noticias macro (NYT + FOMC)

Nuevo `src/data/nyt.py`:
- Archive API `/svc/archive/v1/{year}/{month}.json`, de 2014-12 a 2025-12; crudo por mes en `raw/nyt/YYYY-MM.json`.
- Filtro: `news_desk` o `section_name` en `news.nyt.news_desks` **y** (desk de Business/Economy/DealBook/Financial **o** el titular o el abstract contiene alguna `macro_keywords`, sin distinguir mayúsculas).
- Campos: `ts_utc` desde `pub_date`; `title` = `headline.main`; `summary` = `abstract`; `source="nyt"`; `category="macro"`; `url`.
- Timestamps: si la hora es exactamente medianoche en ET (o un valor por defecto repetido de forma anómala; cuantifícalo), marca `time_known = 0`.

Nuevo `src/data/fomc.py`:
- Comunicados de decisión y actas 2014-12 a 2025-12 desde federalreserve.gov (calendarios históricos por año). Hora: 14:00 ET para los comunicados (verifica cambios de horario) y la hora publicada para las actas.
- Un documento = un registro con `title` = primera oración del comunicado y `summary` = texto completo; `source="fomc"`, `category="macro"`, `time_known=1`.
- Opcional, no bloqueante: score hawkish/dovish con un modelo entrenado sobre textos del FOMC (p. ej. `gtfintechlab/FOMC-RoBERTa`; verifica que exista y su licencia), guardado como columna aparte.

Entregar: artículos NYT filtrados por mes; porcentaje con `time_known=0`; número de documentos FOMC por año (≈ 8 decisiones más reuniones extraordinarias de 2020).

## 8. Fase 6: calendario de eventos (sin texto)

Nuevo `src/data/events.py` → `processed/events.parquet` (`ts_et`, `date`, `event_type`, `entity`, `source`, `known_since`):
- `FOMC_DECISION`, `FOMC_MINUTES`: de la Fase 5.
- `CPI`, `NFP`, `PPI`: fechas de publicación históricas vía FRED API `fred/release/dates` (busca los `release_id` con `fred/releases`; no los asumas). Hora 08:30 ET.
- `EARNINGS_{ENTITY}` para `U`: SEC `data.sec.gov/submissions/CIK##########.json` (incluye las páginas de `files` para el histórico), formularios 8-K cuyo campo `items` contenga `2.02`, usando `acceptanceDateTime`.
- `known_since`: FOMC y BLS se publican con un año de antelación → `known_since` = 1 de enero del año. Resultados → `ts_et` − 14 días (aproximación documentada como limitación).

Entregar: conteo por tipo y año.

## 9. Fase 7: corpus unificado, alineación y embeddings

### Corpus (`processed/news_all.parquet`)
- `company`: FNSPID con `ts < switchover_date` ∪ AV con `ts ≥ switchover_date`.
- `macro`: NYT + FOMC (todo el periodo).
- El solape (FNSPID y AV de `overlap_start` a `switchover_date`) va a `processed/news_overlap.parquet` **solo** para calibración.
- `text` según `news.text_mode` (`title` o `title + ". " + summary` truncado a `news.max_chars`).
- Columnas: `article_id` (= `arange` tras ordenar por `ts_utc`, invariante que exige `embeddings.py`), `ts_utc`, `time_known`, `category`, `source`, `symbols`, `entity_weight` (peso proxy del mes; para `macro` = 1), `title`, `summary`, `text`, `url`.

### `src/data/alignment.py`
- Implementa D7: `ts_effective = ts_utc` si `time_known = 1`; si no, `fecha D (ET) 23:59:59 ET`. La alineación usa `ts_effective`; conserva `ts_utc`.
- Propaga `category`, `source` y `entity_weight`. Nuevo campo `segment` ∈ {`company_in`, `company_off`, `macro_in`, `macro_off`}.
- Test explícito: un artículo con solo fecha D nunca cae en una vela de la sesión D.

### `src/data/embeddings.py`
- Corre sobre `news_all.parquet` y, en una pasada separada, sobre `news_overlap.parquet` (`embeddings_overlap/`).
- Con `text_mode: title` usa `max_tokens: 64` (más rápido).

### Calibración del empalme (`reports/news_overlap.md`)
Con los mismos tickers y días de 2022-03 a 2023-12:
- Artículos por día por fuente.
- Correlación del sentimiento diario FinBERT (`p_pos − p_neg`) agregado por ticker y global entre FNSPID y AV.
- Comparación de distribuciones (cuantiles).
- Propuesta de normalización: conteos con z-score rodante por fuente y, si las distribuciones de score difieren, mapeo por cuantiles AV→FNSPID ajustado solo con el solape.

**No la apliques sin dejar las cifras en el informe.**

## 10. Fase 8: integración mínima con S = 4 segmentos

Generaliza de 2 a `S` segmentos (con `S` derivado de la configuración), sin cambiar la lógica:

| Archivo | Cambio |
|---|---|
| `src/features/dataset.py` | `build_article_index` → `(N, S, k_max)` con `k` por segmento desde config; además `art_weight` `(N, S, k_max)` con `entity_weight`. `compute_candle_mean_cls` → `(N, S, d)`. `HybridDataset._text` hace `reshape` con `S`, no 2, y devuelve también el peso. |
| `src/features/news_features.py` | Features por segmento de los 4: `n_*`, `sent_mean_*` (media **ponderada** por `entity_weight`), `known_frac_*`, `sent_ewm_*`. Conteos normalizados por fuente según el informe de solape. |
| `src/models/text_branch.py` | `seg_emb = nn.Embedding(S, d_model)`. En `ArticleAttentionPooling`, añade `+ gamma * log(weight)` a los scores, análogo a `beta * known` (`gamma` inicializado a 0). |
| `src/models/hybrid.py` | Pasa `S` y el peso; ajusta `INPUT_KEYS` en `src/models/trainer.py`. |
| `src/models/timegan.py` | `CondProjector` y `build_conditions` aceptan `S` medias `[CLS]` (una proyección por segmento). |
| `src/train.py` | La huella (`fingerprint`) de `candle_mean_cls` y del modelo incluye `news.*` relevante, `S` y `text_mode`; `data.sample_start` filtra `train_pos/val_pos/test_pos` (implementarlo en `src/features/pipeline.py::prepare_fold`). Con `test_symbol: null`, la ruta de `prepare_test_asset_fold` no se ejecuta. |
| `src/data/synthetic.py` | El bundle sintético genera las 4 categorías y segmentos, `entity_weight` y algún artículo sin hora para el test de D7. |

El modo smoke debe seguir corriendo en menos de 1 minuto en CPU.

## 11. Fase 9: documentación

- `README.md`: periodo 2015–2025; runbook nuevo en orden (precios AV, validación, universo, FNSPID, AV news, NYT, FOMC, eventos, corpus, alineación, embeddings, entrenamiento) con tiempos estimados y número de llamadas de Alpha Vantage.
- `docs/superpowers/specs/2026-09-13-qqq-hybrid-multimodal-design.md`: añade al inicio una nota que remita a esta spec para datos y periodo.
- `notebooks/build_notebooks.py`: celdas de exploración para cobertura por fuente, categoría y año.

## 12. Orden de ejecución con la suscripción

1. **Antes de pagar:** Fases 0, 2 (la parte SEC), 3, 5, 6 y todo el código y los tests de las Fases 1, 4 y 7–8 con fixtures.
2. **Día 1 de la suscripción:** sonda de la Fase 4 → precios de la Fase 1 (~300 llamadas) → precios de la Fase 2 (~80 llamadas) → descarga de noticias de la Fase 4 (~3–8 mil llamadas, varias horas a 75 por minuto).
3. Validar los informes de las Fases 1 y 4 **antes de cancelar** la suscripción. Si falta algo, se reanuda (las descargas son idempotentes).

## 13. Qué entregar al terminar

Un mensaje final con:
- la ruta de cada informe de `reports/`;
- las cifras clave: cobertura de AV, sesiones de QQQ, imputadas, correlación AV–Databento, tamaño de `U`, artículos por categoría y año, correlación del solape;
- las desviaciones respecto a esta spec y su motivo;
- el resultado de `pytest -q` y del modo smoke.
