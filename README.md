# Sistema híbrido multimodal para predicción de retornos de QQQ (2015–2025)

Predicción del retorno logarítmico de **QQQ** a la siguiente vela de 30 minutos (`y1`) y a
5 sesiones (`y65`, 65 velas RTH) en el periodo **2015–2025** (con calentamiento de indicadores y
FFD desde 2014-01-01) mediante un modelo multitarea que fusiona una rama temporal
(Temporal Fusion Transformer con Redes de Selección de Variables) y una rama semántica
(FinBERT congelado sobre titulares alineados causalmente en $S = 4$ segmentos: `company_in`,
`company_off`, `macro_in`, `macro_off` ponderados por capitalización proxy del Nasdaq-100),
mediante atención cruzada Text-Time con compuerta. La validación es walk-forward purgada con
embargo (7 pliegues OOS anuales, 2019–2025, según `cv.n_folds` y `cv.test_start`), y un TimeGAN condicional con crítico WGAN-GP inyecta
shocks sintéticos como regularización. Todo el entrenamiento se registra en MLflow.

- **Especificación de datos y periodo 2015–2025**: `docs/superpowers/specs/2026-10-23-alpha-vantage-qqq-y-noticias.md`.
- **Especificación de arquitectura base**: `docs/superpowers/specs/2026-09-13-qqq-hybrid-multimodal-design.md`.

## Estructura

```
configs/          default.yaml (2014–2025, QQQ único, S=4), colab.yaml, smoke.yaml
notebooks/        exploration.ipynb, validation.ipynb (generados por build_notebooks.py)
reports/          informes de validación y auditoría por fase (Fases 0 a 9)
src/data/         alphavantage, ohlcv_loader, universe, fnspid, av_news, nyt, fomc,
                  events, corpus, alignment, embeddings, calendar, synthetic
src/features/     FFD, indicadores, features de noticias (16 cols, S=4), mRMR, targets, dataset, pipeline
src/models/       TFT, rama de texto (S=4 + log-weight), fusión TTCA, cabezales, pérdidas, TimeGAN, trainer
src/evaluation/   purged walk-forward, métricas
src/backtesting/  señal por umbral y motor de P&L
src/visualization/ figuras y utilidades MLflow
src/train.py      entrypoint con el Run de MLflow
tests/            pytest en CPU sin red (con fixtures en tests/fixtures/)
```

## Instalación local (tests y smoke)

```bash
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.train --config configs/smoke.yaml
```

El modo smoke genera datos sintéticos con los 4 segmentos (`company_in`, `company_off`, `macro_in`,
`macro_off`) y ejecuta el pipeline completo en CPU en menos de un minuto. Sus runs quedan en `data/smoke/mlruns`.

## Runbook completo (2015–2025)

1. Configura tus variables en `.env` (o en Secretos de Colab; todas las claves se leen de ambos sitios):
   - `ALPHAVANTAGE_API_KEY` (Alpha Vantage Premium, 75 req/min)
   - `NYT_API_KEY` (NYT Archive API, gratuita)
   - `FRED_API_KEY` (FRED API, gratuita)
   - `SEC_USER_AGENT` (`Nombre Apellido email@dominio.com`, obligatorio para `data.sec.gov`)
   - `DATABENTO_API_KEY` (opcional, para referencia cruzada)
2. **Antes de activar Alpha Vantage Premium** (el mes de pago solo se aprovecha si todo lo demás ya funciona):
   - `python -m pytest -q` y `python -m src.train --config configs/smoke.yaml` en verde.
   - `python -m src.data.universe --config configs/default.yaml --sec-only`: descarga gratis los `companyfacts` de la SEC y escribe en `reports/universe.md` la cobertura de acciones por entidad. Las 7 entidades imprescindibles (AAPL, MSFT, AMZN, GOOGL, META, NVDA, TSLA) deben tener dato todos los meses.
   - Etapas 5, 7, 8 y 9 (no usan Alpha Vantage) ya ejecutadas.
3. Ejecuta las etapas en este orden estricto. Los comandos de descarga terminan con código de salida distinto de 0 si algo queda pendiente; no sigas con la etapa siguiente en ese caso.

| Orden | Etapa | Comando | Salida principal | Llamadas AV | Tiempo estimado |
|---:|---|---|---|---:|---|
| 1 | **Sonda AV News** | `python -m src.data.av_news --config configs/default.yaml --probe` | `reports/av_news_probe.md` (inicio de cobertura $\ge$ 2022-03 y volumen de un día; falla si la API no devuelve artículos) | 4 | 10 s |
| 2 | **Precios QQQ (AV)** | `python -m src.data.alphavantage --config configs/default.yaml --intervals 1min,30min,daily` | `raw/av/qqq_{1min,30min,daily}/` y `raw/av/qqq_30min_from_1m/` (2014–2025) | 289 (144 + 144 + 1) | 5–10 min |
| 3 | **Rejilla RTH y Validación** | `python -m src.data.ohlcv_loader --config configs/default.yaml --source av_1m` <br> `python -m src.data.alphavantage --config configs/default.yaml --validate` | `processed/qqq_30min.parquet` <br> `reports/qqq_av_validation.md` (con veredicto PASA/FALLA) | 0 | 2 min |
| 4 | **Universo $U$ y Pesos** | `python -m src.data.universe --config configs/default.yaml` | `processed/ndx_weights_monthly.parquet`, `processed/news_universe.json`, `reports/universe.md` | 41 (un diario por ticker vigente) | 1–2 min |
| 5 | **FNSPID (2014-12..2023-12-10)** | `python -m src.data.fnspid --config configs/default.yaml` | `processed/news_ndx.parquet`, `reports/fnspid_audit.md` (usa el CSV de `raw/fnspid/` si ya está; si no, descarga 22 GB) | 0 | 30–60 min |
| 6 | **AV News (2022-03..2025-12)** | `python -m src.data.av_news --config configs/default.yaml` | `raw/av_news/`, `processed/news_av.parquet`, `reports/av_news.md` | base (43 símbolos + 6 topics) $\times$ 46 meses $\approx$ 2 250, más las particiones de las ventanas con 1 000 artículos | de varias horas a un día; la sonda mide el volumen |
| 7 | **Noticias Macro: NYT** | `python -m src.data.nyt --config configs/default.yaml` | `raw/nyt/*.json`, `reports/macro_news.md` | 0 | 30 min (133 meses, 12 s entre llamadas) |
| 8 | **Noticias Macro: FOMC** | `python -m src.data.fomc --config configs/default.yaml` | `raw/fomc/*.html`, `reports/macro_news.md` | 0 | 1–2 min (181 docs) |
| 9 | **Calendario de Eventos** | `python -m src.data.events --config configs/default.yaml` | `processed/events.parquet`, `reports/events.md` | 0 | 1–2 min |
| 10 | **Corpus Unificado y Solape** | `python -m src.data.corpus --config configs/default.yaml` | `processed/news_{company,macro,all,overlap}.parquet` | 0 | 1 min |
| 11 | **Alineación Causal (D7)** | `python -m src.data.alignment --config configs/default.yaml` | `processed/news_aligned.parquet` | 0 | 1 min |
| 12 | **Embeddings FinBERT** | `python -m src.data.embeddings --config configs/default.yaml` | `embeddings/{cls_fp16.npy,probs.parquet}`, `embeddings_overlap/` y `reports/news_overlap.md` | 0 | 15–30 min (GPU, `max_tokens=64` con `text_mode: title`) |
| 13 | **Entrenamiento Walk-Forward** | `python -m src.train --config configs/colab.yaml` (o `configs/default.yaml` en local) | `artifacts/`, `mlruns/` (7 pliegues OOS 2019–2025) | 0 | varias horas (GPU) |

Comprobaciones antes de cancelar la suscripción de Alpha Vantage:

- `reports/qqq_av_validation.md`: todas las líneas del veredicto en **PASA**.
- `reports/av_news.md`: ningún mes de 2024–2025 sin artículos para el top 10, ninguna ventana truncada o ilegible, y contraste de zona horaria. `python -m src.data.av_news` termina con código 1 si algún top 10 tiene un mes vacío.
- Resultado de la descarga real (2026-12-04, con `news.av.start=2014-12-01`): la API tiene artículos desde 2015, así que la sonda de la etapa 1 se detiene con su alerta de D4; el contraste de zona horaria sale "NO CONCLUYENTE" y la hora se descarta (ver "Qué fuentes aportan hora intradía"); el único mes vacío del top 10 es ASML en 2025-08; seis ventanas de un minuto de `topics=financial_markets` quedan saturadas (macro de AV, solo para ablación).
- La etapa 6 descarga todos los símbolos candidatos, no solo los de $U$: `python -m src.data.av_news --normalize-only` rehace `news_av.parquet` sin red si $U$ cambia después. Con `--only tickers` se asegura primero lo imprescindible.

Etapas incompletas: `ohlcv_loader` falla si faltan meses o hay sesiones sin ninguna vela real (`--allow-missing` para aceptarlo), y `corpus` falla si falta alguna entrada (`--allow-missing av,weights` para construir un corpus de prueba sin Alpha Vantage). `embeddings` se niega a reanudar si el corpus cambió; usa `--force` para recalcular.

### Notas sobre caché y reanudación

- Al empezar el entrenamiento en Colab (`configs/colab.yaml`), `embeddings/cls_fp16.npy` se copia una vez al disco local (`/content/emb_cache`) y se mapea desde ahí.
- Cada etapa es idempotente y reanudable. `train.py` reutiliza `artifacts/ffd.json`, `features/candle_mean_cls.npy`, `timegan.pt` y `model_best.pt` solo si el marcador `.done` coincide con la huella `sha256` que incluye datos, pliegues, $S = 4$, `text_mode`, `news_k`, `art_weight`, el contenido de los embeddings y `CACHE_VERSION` (constante de `src/train.py`; súbela si cambias el código del modelo o del GAN).
- Ablación sin inyección sintética: `python -m src.train --config configs/default.yaml gan.enabled=false data.root=./data_sin_gan`. Usa otro `data.root` (con los mismos `processed/` y `embeddings/`): las variantes comparten `artifacts/fold{k}` y la ablación pisaría los pesos del modelo principal.
- Ablación sin noticias: `python -m src.train --config configs/default.yaml news.enabled=false gan.enabled=false data.root=./data/sin_noticias`. Con `news.enabled=false` el modelo se queda en el TFT y los cabezales (sin rama de texto ni atención cruzada), las variables de sentimiento no se ofrecen a mRMR y la compuerta se registra en 0. También necesita su propio `data.root`.

Para inspeccionar MLflow en Windows PowerShell:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"; mlflow ui --backend-store-uri ./data/mlruns
```

## Metodología en breve

- **Alineación intradiaria y Regla D7.** Si `time_known == 1`, `ts_effective = ts_utc`. Si `time_known == 0` (solo fecha $D$ en ET), `ts_effective = D 23:59:59 ET`: un artículo sin hora nunca contamina las velas RTH de la sesión $D$ y entra en el bucket `off` previo a la sesión $D+1$. Segmentos $S = 4$: `company_in`, `company_off`, `macro_in`, `macro_off`.
- **Qué fuentes aportan hora intradía.** Solo los documentos del FOMC. FNSPID se trata como solo-fecha (sus pocas horas no son fiables y se corta en 2023-12-10, a partir de ahí los sellos están adelantados) y NYT también (`pub_date` es la primera publicación y el titular es de la última versión; `news.nyt.intraday_time: true` lo reactiva solo como ablación). Alpha Vantage entra también solo con fecha (`news.av.intraday_time: false`): la descarga real del 2026-12-04 mostró que `time_published` no es la hora de publicación (notas de cierre de MarketWatch en hora ET etiquetada como UTC, comunicados de resultados sellados 11–14 h antes de emitirse, hora modal que se desplaza de un trimestre a otro) y el contraste de `reports/av_news.md` sale no concluyente. `sanitize_av_news` descarta además los editores de `news.av.drop_publishers` (páginas que se reescriben con sello antiguo) y los titulares que citan un año posterior al de su sello. Consecuencia: `company_in` está vacío en todo el periodo y `macro_in` solo contiene el FOMC. El empalme es `news.switchover_date = 2023-12-11`, el día siguiente al último sello fiable de FNSPID.
- **Ponderación por capitalización proxy.** Peso mensual = acciones en circulación causales (`filed <= fin_de_mes` en SEC `companyfacts`, dato más vigente con caducidad de 18 meses) $\times$ cierre diario **sin ajustar** de fin de mes, sobre los candidatos del Nasdaq-100. Cada artículo de `company` lleva como `entity_weight` el peso del **mes anterior** al suyo (el del propio mes se calcula con un cierre posterior al artículo); `macro` lleva peso `1.0`. En el top-k por vela, los empates de instante se resuelven por ese peso.
- **FFD.** `w_0 = 1`, `w_k = -w_{k-1} (d - k + 1) / k`, truncado en `|w_k| < 1e-4`; se elige el mínimo `d` con ADF `p < 0.05` sobre el entrenamiento del pliegue 1.
- **mRMR FCQ.** Relevancia por estadístico F (máximo sobre ambos horizontes), redundancia por correlación absoluta media, selección iterativa por cociente. Las columnas con menos del 1 % de filas de entrenamiento distintas de la moda (`features.min_support`) no se ofrecen a mRMR, y las features estandarizadas se recortan a $\pm 10$ (`features.clip_z`).
- **Purga, embargo y `sample_start`.** El año 2014 calienta indicadores y FFD; `prepare_fold` filtra `train_pos`, `val_pos` y `test_pos` a `ts_close >= 2015-01-01`. `train_end = test_start - 2H`; validación interna con purga de `H`.
- **Rama de texto ($S = 4$).** `alpha = softmax(w^T tanh(W e) + beta * time_known + gamma * log(weight))`, `E = sum alpha_k e_k`, `seg_emb = nn.Embedding(4, d_model)` y `pos_emb`.
- **TTCA y MTL.** `Q = W_Q H`, `K = W_K T`, `V = W_V T`, `g = sigmoid(W_g [H; C])`, `F = LN(H + g * C)`. Pérdida Huber con pesos de incertidumbre de Kendall (`lambda_syn` para muestras sintéticas).
- **TimeGAN cWGAN-GP.** Condición formada por las 4 medias `[CLS]` proyectadas por segmento más el one-hot del decil de volatilidad realizada (`rvol_65`).
