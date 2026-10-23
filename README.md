# Sistema híbrido multimodal para predicción de retornos de QQQ (2015–2025)

Predicción del retorno logarítmico de **QQQ** a la siguiente vela de 30 minutos (`y1`) y a
5 sesiones (`y65`, 65 velas RTH) en el periodo **2015–2025** (con calentamiento de indicadores y
FFD desde 2014-01-01) mediante un modelo multitarea que fusiona una rama temporal
(Temporal Fusion Transformer con Redes de Selección de Variables) y una rama semántica
(FinBERT congelado sobre titulares alineados causalmente en $S = 4$ segmentos: `company_in`,
`company_off`, `macro_in`, `macro_off` ponderados por capitalización proxy del Nasdaq-100),
mediante atención cruzada Text-Time con compuerta. La validación es walk-forward purgada con
embargo (5 pliegues OOS en 2022–2025), y un TimeGAN condicional con crítico WGAN-GP inyecta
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

1. Configura tus variables en `.env` (o en Secretos de Colab):
   - `ALPHAVANTAGE_API_KEY` (Alpha Vantage Premium, 75 req/min)
   - `NYT_API_KEY` (NYT Archive API, gratuita)
   - `FRED_API_KEY` (FRED API, gratuita)
   - `SEC_USER_AGENT` (`Nombre Apellido email@dominio.com`, obligatorio para `data.sec.gov`)
   - `DATABENTO_API_KEY` (opcional, para referencia cruzada)
2. Ejecuta las etapas en este orden estricto:

| Orden | Etapa | Comando | Salida principal | Llamadas AV | Tiempo estimado |
|---:|---|---|---|---:|---|
| 1 | **Sonda AV News** | `python -m src.data.av_news --config configs/default.yaml --probe` | `reports/av_news_probe.md` (verifica inicio $\ge$ 2022-03) | 2 | 5 s |
| 2 | **Precios QQQ (AV)** | `python -m src.data.alphavantage --config configs/default.yaml --intervals 1min,30min,daily` | `raw/qqq/{1min,30min,daily}/` (2014–2025) | ~289 (144 + 144 + 1) | 4–5 min |
| 3 | **Rejilla RTH y Validación** | `python -m src.data.ohlcv_loader --config configs/default.yaml --source av_1m` <br> `python -m src.data.alphavantage --config configs/default.yaml --validate` | `processed/qqq_30min.parquet` <br> `reports/qqq_av_validation.md` | 0 | 2 min |
| 4 | **Universo $U$ y Pesos** | `python -m src.data.universe --config configs/default.yaml` | `processed/ndx_weights_monthly.parquet`, `processed/news_universe.json`, `reports/universe.md` | ~82 (41 tickers $\times$ 2) | 2–3 min |
| 5 | **FNSPID (2014-12..2023-12)** | `python -m src.data.fnspid --config configs/default.yaml` | `processed/news_ndx.parquet`, `reports/fnspid_audit.md` | 0 | 30–60 min |
| 6 | **AV News (2022-03..2025-12)** | `python -m src.data.av_news --config configs/default.yaml` | `processed/news_av.parquet`, `reports/av_news.md` | ~3 000 – 8 000 | 1–2 h (a 75 req/min) |
| 7 | **Noticias Macro: NYT** | `python -m src.data.nyt --config configs/default.yaml` | `raw/nyt/*.json`, `reports/macro_news.md` | 0 | 15–20 min (133 meses) |
| 8 | **Noticias Macro: FOMC** | `python -m src.data.fomc --config configs/default.yaml` | `raw/fomc/*.html`, `reports/macro_news.md` | 0 | 1–2 min (180 docs) |
| 9 | **Calendario de Eventos** | `python -m src.data.events --config configs/default.yaml` | `processed/events.parquet`, `reports/events.md` | 0 | 1–2 min |
| 10 | **Corpus Unificado y Solape** | `python -m src.data.corpus --config configs/default.yaml` | `processed/news_all.parquet`, `processed/news_overlap.parquet`, `reports/news_overlap.md` | 0 | 1 min |
| 11 | **Alineación Causal (D7)** | `python -m src.data.alignment --config configs/default.yaml` | `processed/news_aligned.parquet` | 0 | 1 min |
| 12 | **Embeddings FinBERT** | `python -m src.data.embeddings --config configs/default.yaml` | `embeddings/{cls_fp16.npy,probs.parquet}` y `embeddings_overlap/` | 0 | 15–30 min (GPU, `max_tokens=64`) |
| 13 | **Entrenamiento Walk-Forward** | `python -m src.train --config configs/default.yaml` | `artifacts/`, `mlruns/` (5 pliegues OOS 2022–2025) | 0 | 1–3 h (GPU) |

### Notas sobre caché y reanudación

- Al empezar el entrenamiento en Colab (`configs/colab.yaml`), `embeddings/cls_fp16.npy` se copia una vez al disco local (`/content/emb_cache`) y se mapea desde ahí.
- Cada etapa es idempotente y reanudable. `train.py` reutiliza `artifacts/ffd.json`, `features/candle_mean_cls.npy`, `timegan.pt` y `model_best.pt` solo si el marcador `.done` coincide con la huella `sha256` que incluye datos, pliegues, $S = 4$, `text_mode`, `news_k` y `art_weight`.
- Ablación sin inyección sintética: `python -m src.train --config configs/default.yaml gan.enabled=false`.

Para inspeccionar MLflow en Windows PowerShell:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"; mlflow ui --backend-store-uri ./data/mlruns
```

## Metodología en breve

- **Alineación intradiaria y Regla D7.** Si `time_known == 1`, `ts_effective = ts_utc`. Si `time_known == 0` (solo fecha $D$ en ET), `ts_effective = D 23:59:59 ET`: un artículo sin hora nunca contamina las velas RTH de la sesión $D$ y entra en el bucket `off` previo a la sesión $D+1$. Segmentos $S = 4$: `company_in`, `company_off`, `macro_in`, `macro_off`.
- **Ponderación por capitalización proxy.** Los artículos de `company` llevan `entity_weight` derivado de acciones en circulación causales (`filed <= fin_de_mes` en SEC `companyfacts`) $\times$ precio ajustado mensual sobre los candidatos del Nasdaq-100 (`macro` lleva peso `1.0`).
- **FFD.** `w_0 = 1`, `w_k = -w_{k-1} (d - k + 1) / k`, truncado en `|w_k| < 1e-4`; se elige el mínimo `d` con ADF `p < 0.05` sobre el entrenamiento del pliegue 1.
- **mRMR FCQ.** Relevancia por estadístico F (máximo sobre ambos horizontes), redundancia por correlación absoluta media, selección iterativa por cociente.
- **Purga, embargo y `sample_start`.** El año 2014 calienta indicadores y FFD; `prepare_fold` filtra `train_pos`, `val_pos` y `test_pos` a `ts_close >= 2015-01-01`. `train_end = test_start - 2H`; validación interna con purga de `H`.
- **Rama de texto ($S = 4$).** `alpha = softmax(w^T tanh(W e) + beta * time_known + gamma * log(weight))`, `E = sum alpha_k e_k`, `seg_emb = nn.Embedding(4, d_model)` y `pos_emb`.
- **TTCA y MTL.** `Q = W_Q H`, `K = W_K T`, `V = W_V T`, `g = sigmoid(W_g [H; C])`, `F = LN(H + g * C)`. Pérdida Huber con pesos de incertidumbre de Kendall (`lambda_syn` para muestras sintéticas).
- **TimeGAN cWGAN-GP.** Condición formada por las 4 medias `[CLS]` proyectadas por segmento más el one-hot del decil de volatilidad realizada (`rvol_65`).
