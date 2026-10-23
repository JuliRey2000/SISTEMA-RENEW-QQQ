# Sistema híbrido multimodal para predicción de retornos de QQQ

> **Nota de actualización (2026-10-23):** Para la arquitectura de datos, el activo único `QQQ` (`2014-01-01` a `2025-12-31`, muestras efectivas `2015-01-01`–`2025-12-31`), la ingesta de precios desde Alpha Vantage validada contra Databento, el universo dinámico $U$ con pesos SEC `companyfacts`, el corpus multi-fuente (`FNSPID` + `Alpha Vantage NEWS_SENTIMENT` + `NYT Archive` + `FOMC` + calendario de eventos `FRED/SEC`), la regla causal `D7` para artículos sin hora y la generalización a $S = 4$ segmentos (`company_in`, `company_off`, `macro_in`, `macro_off`), prevalece la especificación `docs/superpowers/specs/2026-10-23-alpha-vantage-qqq-y-noticias.md`.

Fecha: 2026-09-13
Estado: diseño aprobado por secciones en conversación; actualizado por `2026-10-23-alpha-vantage-qqq-y-noticias.md`.

## 1. Objetivo

Predecir con un único modelo dos retornos logarítmicos del ETF QQQ sobre velas de 30 minutos en horario regular (RTH, 9:30 a 16:00 ET, 13 velas por sesión):

- Horizonte corto: retorno de la siguiente vela, `y1_t = ln(C_{t+1} / C_t)`.
- Horizonte largo: retorno acumulado a 5 sesiones, `y65_t = ln(C_{t+65} / C_t)`.

Datos históricos de 2015-01-01 a 2023-12-31. Precio y volumen desde Alpha Vantage; texto desde el corpus FNSPID alineado a la vela intradiaria exacta. El sistema entrena en Google Colab Pro, persiste todo en Google Drive y registra experimentos en MLflow.

## 2. Decisiones tomadas con el usuario

| Tema | Decisión |
|---|---|
| Corpus de noticias | Artículos de FNSPID cuyo `Stock_symbol` pertenece a la lista de constituyentes históricos del Nasdaq-100 entre 2015 y 2023. |
| Fuente OHLCV | Alpha Vantage `TIME_SERIES_INTRADAY` a 30 min. En la key actual el endpoint es premium (probado el 2026-09-13). El usuario contratará un mes de Alpha Vantage Premium. |
| Horizonte largo | 65 velas RTH. Sin extended hours. |
| FinBERT | `ProsusAI/finbert`, congelado. |
| Filas de FNSPID sin hora | Se conservan, marcadas `time_known = 0`, y caen en el bucket fuera de horario de su fecha. |
| Backtest | Long/short por umbral con costos y slippage parametrizados. |
| Idioma | Comentarios, docstrings y README en español; identificadores en inglés. |
| Enfoque | PyTorch puro y modular. Sin Lightning ni pytorch-forecasting. |
| Ejecución | Código en el repositorio local; cómputo en Colab Pro; persistencia en Drive. Tests locales con torch CPU. |
| Balanceo MTL | Uncertainty Weighting de Kendall. GradNorm queda fuera de alcance. |

## 3. Topología de ejecución

- El repositorio es un paquete Python instalable (`pyproject.toml`) con un `requirements.txt` fijado para Colab.
- Colab clona el repositorio, monta Drive y ejecuta scripts con `python -m src.<modulo>` o los notebooks.
- `data_root` es configurable. En Colab apunta a `/content/drive/MyDrive/qqq_hybrid/`. Localmente a `./data/`.
- Todo lo persistente vive bajo `data_root`: parquets, memmap de embeddings, checkpoints, `mlruns/`.
- El CSV de FNSPID de unos 22 GB se descarga al disco efímero de Colab, se filtra por chunks y solo el parquet filtrado se guarda en Drive.
- Presupuesto de Drive estimado: velas y features menos de 100 MB; noticias filtradas cerca de 1 GB; embeddings fp16 entre 3 y 5 GB; checkpoints y MLflow 1 a 2 GB.
- Secretos: `ALPHAVANTAGE_API_KEY` se lee de variable de entorno o de `.env` ignorado por git. En Colab, de `google.colab.userdata`. La key nunca se escribe en código ni en configs.

Layout en `data_root`:

```
data_root/
├── raw/qqq_30min/YYYY-MM.parquet      # caché por mes de Alpha Vantage
├── raw/fnspid/                        # solo en disco efímero de Colab
├── processed/qqq_30min.parquet        # rejilla RTH limpia
├── processed/news_ndx.parquet         # artículos filtrados y deduplicados
├── processed/news_aligned.parquet     # artículo -> vela, segmento, flags
├── embeddings/cls_fp16.npy            # memmap N x 768
├── embeddings/probs.parquet           # probabilidades de sentimiento por artículo
├── features/                          # features e índices de ventanas por pliegue
├── artifacts/fold{k}/                 # checkpoints, scalers, listas mRMR, GAN
└── mlruns/                            # file store de MLflow
```

## 4. Estructura del repositorio

```
project/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── configs/
│   ├── default.yaml
│   ├── colab.yaml
│   └── smoke.yaml
├── notebooks/
│   ├── exploration.ipynb
│   └── validation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── train.py
│   ├── data/
│   │   ├── alphavantage.py
│   │   ├── ohlcv_loader.py
│   │   ├── nasdaq100.py
│   │   ├── calendar.py
│   │   ├── fnspid.py
│   │   ├── alignment.py
│   │   └── embeddings.py
│   ├── features/
│   │   ├── fracdiff.py
│   │   ├── indicators.py
│   │   ├── news_features.py
│   │   ├── mrmr.py
│   │   ├── targets.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── layers.py
│   │   ├── tft.py
│   │   ├── text_branch.py
│   │   ├── fusion.py
│   │   ├── heads.py
│   │   ├── losses.py
│   │   ├── hybrid.py
│   │   └── timegan.py
│   ├── backtesting/
│   │   ├── strategy.py
│   │   └── engine.py
│   ├── evaluation/
│   │   ├── purged_cv.py
│   │   └── metrics.py
│   └── visualization/
│       ├── plots.py
│       └── mlflow_utils.py
└── tests/
```

Responsabilidad de cada módulo:

| Módulo | Responsabilidad | Depende de |
|---|---|---|
| `config.py` | Carga `default.yaml`, aplica overrides de otro YAML y de CLI con notación punto. Expone dataclasses tipadas. | pyyaml |
| `train.py` | Entrypoint. Abre el run de MLflow, itera pliegues, entrena GAN y modelo híbrido, evalúa, backtestea, registra artefactos. | todo `src/` |
| `data/alphavantage.py` | Descarga mes a mes, caché parquet, detección de rate limit y de endpoint premium, idempotencia. | requests, pandas |
| `data/ohlcv_loader.py` | Une la caché mensual, normaliza esquema y zona horaria, reindexa contra el calendario RTH, valida 13 velas por sesión. | `calendar.py` |
| `data/nasdaq100.py` | Lista estática de tickers que pertenecieron al NDX entre 2015 y 2023, con fuente documentada. | ninguno |
| `data/calendar.py` | Sesiones NYSE y rejilla de cierres de vela RTH de 30 min, con zona horaria `America/New_York`. | pandas_market_calendars |
| `data/fnspid.py` | Descarga el CSV desde Hugging Face, lo lee por chunks, filtra por ticker y fecha, deduplica, escribe parquet. | huggingface_hub, `nasdaq100.py` |
| `data/alignment.py` | Asigna cada artículo a una vela y a un segmento `in` u `off`. Garantiza que el cierre de la vela es posterior a la publicación. | `calendar.py` |
| `data/embeddings.py` | Inferencia FinBERT en fp16 por bloques reanudables. Escribe memmap de `[CLS]` y parquet de probabilidades. | transformers, torch |
| `features/fracdiff.py` | Pesos FFD, aplicación con ventana fija, búsqueda de `d` mínima con ADF. | statsmodels |
| `features/indicators.py` | Indicadores técnicos en pandas puro. | pandas |
| `features/news_features.py` | Agregados escalares por vela y segmento a partir de `probs.parquet` y `news_aligned.parquet`. | pandas |
| `features/mrmr.py` | mRMR variante FCQ. | numpy, scikit-learn |
| `features/targets.py` | Targets a 1 y 65 velas y estandarización por pliegue. | pandas |
| `features/dataset.py` | Ventanas, índices de artículos por vela, `Dataset` y `collate_fn` que lee del memmap. | torch, numpy |
| `models/layers.py` | GLU, GRN, GatedAddNorm. | torch |
| `models/tft.py` | Embedding por variable, VSN, LSTM, atención interpretable, GRN posicional. | `layers.py` |
| `models/text_branch.py` | Agregación por atención de artículos por vela y segmento. Vector "sin noticias". Embedding de segmento. | torch |
| `models/fusion.py` | TTCA: Q desde TFT, K y V desde texto, compuerta sigmoide. | torch |
| `models/heads.py` | GRN compartida y dos salidas lineales. | `layers.py` |
| `models/losses.py` | Huber ponderada y Uncertainty Weighting. | torch |
| `models/hybrid.py` | Ensamblado end-to-end; devuelve predicciones, media de compuerta y pesos VSN. | todos los `models/` |
| `models/timegan.py` | Embedder, recovery, supervisor, generador, crítico. Entrenamiento en tres fases con WGAN-GP. Muestreo condicionado. | torch |
| `backtesting/strategy.py` | Señal por umbral y exposición con solapamiento para el horizonte largo. | numpy |
| `backtesting/engine.py` | P&L con costos, Sharpe, drawdown, acierto, rotación, buy-and-hold. | pandas |
| `evaluation/purged_cv.py` | Pliegues walk-forward con purga y embargo. | numpy |
| `evaluation/metrics.py` | MSE, MAE, R2, IC de Spearman, acierto direccional por horizonte. | scipy, numpy |
| `visualization/plots.py` | Figuras con matplotlib. | matplotlib |
| `visualization/mlflow_utils.py` | Registro de figuras, tablas y artefactos en MLflow. | mlflow |

## 5. Ingesta numérica

### 5.1 Descarga desde Alpha Vantage

Por cada mes entre 2015-01 y 2023-12 se hace una llamada a `TIME_SERIES_INTRADAY` con `symbol=QQQ`, `interval=30min`, `month=YYYY-MM`, `outputsize=full`, `extended_hours=false`, `adjusted=true`, `datatype=csv`. Son 108 llamadas.

Comportamiento obligatorio:

- Si `raw/qqq_30min/YYYY-MM.parquet` existe, se salta el mes.
- Espaciado configurable entre llamadas, por defecto 1 segundo, para respetar el límite de burst.
- Si la respuesta es JSON con clave `Information` o `Note`, se clasifica en `premium_endpoint`, `rate_limit` u `otro`, se registra, y el proceso termina limpiamente informando meses completados y pendientes. No se escribe parquet para ese mes.
- Si la respuesta es CSV, se valida que tenga columnas `timestamp, open, high, low, close, volume` y al menos una fila.
- Salida por consola: tabla de meses completados, pendientes y motivo de parada.

### 5.2 Normalización

`ohlcv_loader.py` une los parquets mensuales y produce `processed/qqq_30min.parquet` con esquema:

| Columna | Tipo | Significado |
|---|---|---|
| `ts_close` | datetime tz `America/New_York` | Cierre de la vela. Es la clave de alineación. |
| `open, high, low, close` | float64 | Precios ajustados. |
| `volume` | int64 | Volumen. |
| `session_date` | date | Sesión a la que pertenece. |
| `bar_in_session` | int8 | 0 a 12. |

Regla de etiquetado: no se pudo verificar con la key actual si Alpha Vantage etiqueta la vela de 30 min por apertura o por cierre. El cargador lo autodetecta: si los timestamps de una sesión completa van de 09:30 a 15:30 el proveedor etiqueta por apertura y se suman 30 minutos; si van de 10:00 a 16:00 etiqueta por cierre y se dejan igual. El parámetro `data.bar_label: auto|start|end` permite forzar el comportamiento. El resultado de la detección se escribe en el log y se registra en MLflow como parámetro. La rejilla objetivo se construye desde `calendar.py` con `pandas_market_calendars` para NYSE, incluidos cierres anticipados. Las velas ausentes en la descarga se rellenan hacia adelante en precio con volumen cero y se marcan en una columna `imputed`; las sesiones con más de 3 velas ausentes se reportan en el log. Cualquier vela con horario fuera de la rejilla se descarta.

## 6. Ingesta semántica

### 6.1 Constituyentes del Nasdaq-100

`nasdaq100.py` contiene una lista estática de aproximadamente 150 tickers que fueron miembros del índice en algún momento entre 2015 y 2023, con comentario indicando la fuente y la fecha de compilación. No se modela la membresía por fecha: un artículo de un ticker que entró al índice en 2021 se admite también en 2016. Se acepta esta aproximación porque el objetivo es cobertura del universo tecnológico de gran capitalización, no réplica exacta del índice.

### 6.2 Filtrado de FNSPID

Fuente: dataset `Zihan1004/FNSPID` en Hugging Face, archivo `Stock_news/nasdaq_exteral_data.csv`. Se descarga con `huggingface_hub.hf_hub_download` al disco efímero. Se lee con `pandas.read_csv(chunksize=200_000, usecols=[Date, Article_title, Stock_symbol, Url, Publisher, Lsa_summary])`.

Por chunk:

1. Filtrar `Stock_symbol` en la lista del NDX.
2. Parsear `Date` a UTC. Aceptar formatos `YYYY-MM-DD HH:MM:SS UTC` y `YYYY-MM-DD`. Marcar `time_known = 0` cuando la hora es exactamente 00:00:00 o falta.
3. Filtrar fecha entre 2015-01-01 y 2023-12-31.
4. Construir `text = Article_title + ". " + Lsa_summary` truncado a 1000 caracteres; el tokenizador truncará después a 128 tokens.

Al final: deduplicar por `Url` y, para filas sin URL, por `(Article_title, ts_utc redondeado al minuto)`. Los símbolos de las filas duplicadas se agrupan en una lista `symbols`. Salida `processed/news_ndx.parquet` con `article_id` entero secuencial, `ts_utc`, `time_known`, `symbols`, `publisher`, `title`, `text`.

### 6.3 Alineación noticia-vela

`alignment.py` produce `processed/news_aligned.parquet` con `article_id`, `ts_close` de la vela asignada, `segment` en `{in, off}` y `time_known`.

Reglas, con `t` el timestamp en `America/New_York`:

- Si `t` cae en una sesión y `09:30 <= t < 16:00`, la vela es la que cumple `ts_close - 30min <= t < ts_close` y el segmento es `in`.
- En cualquier otro caso (antes de 9:30, en o después de 16:00, fin de semana, festivo), la vela es la primera de la siguiente sesión cuyo `ts_close` sea posterior a `t`, y el segmento es `off`.
- Las filas con `time_known = 0` tienen `t` a 00:00 UTC, que en ET es la tarde-noche del día anterior; caen por la regla anterior en el bucket `off` de la primera vela de su fecha calendario si esa fecha es sesión, o de la siguiente sesión si no lo es.
- Invariante verificado por test: `t < ts_close` para todo artículo asignado. Es la garantía de no fuga.
- Los artículos posteriores a la última vela de 2023 se descartan.

### 6.4 Embeddings FinBERT

`embeddings.py` carga `ProsusAI/finbert` con `torch_dtype=float16` en GPU. Para cada artículo tokeniza `text` con `max_length=128`, `truncation=True`, `padding=True` por lote de 256. Extrae el estado oculto de la última capa en la posición `[CLS]` (768 dimensiones) y el softmax de los logits de clasificación en el orden `positive, negative, neutral` del modelo.

Escritura: memmap `embeddings/cls_fp16.npy` de forma `(N, 768)` float16 indexado por `article_id`, y `embeddings/probs.parquet` con `article_id, p_pos, p_neg, p_neu`. Un archivo `embeddings/progress.json` guarda el último bloque completado de 50 000 artículos para reanudar.

## 7. Features

### 7.1 Targets

`targets.py` calcula `y1` e `y65` sobre el índice posicional de la rejilla RTH. Las últimas 65 velas del dataset quedan sin `y65` y se excluyen del muestreo. Por pliegue se calculan media y desviación de cada target en el tramo de entrenamiento y se guardan en `artifacts/fold{k}/target_scaler.json`. El modelo predice targets estandarizados; las métricas y el backtest desestandarizan.

### 7.2 Diferenciación fraccional

Sobre `x_t = ln(close_t)`. Pesos:

```
w_0 = 1
w_k = -w_{k-1} * (d - k + 1) / k
```

Se truncan los pesos con `|w_k| < tau`, `tau = 1e-4`, y se aplica convolución de ventana fija (método FFD de López de Prado, cap. 5). Las primeras `len(w) - 1` velas quedan NaN y se excluyen.

Búsqueda de `d`: recorrer `d` en `{0.00, 0.05, ..., 1.00}`; para cada uno calcular `adfuller(serie, regression="c", autolag="AIC")` y elegir el mínimo `d` con p-valor menor que 0.05. Se registran en MLflow `ffd_d`, `ffd_adf_pvalue`, `ffd_corr_with_original` y la curva completa como figura. Para evitar fuga, `d` se estima una sola vez sobre el tramo de entrenamiento del pliegue 1 y queda fijo para todos los pliegues; se documenta en el README. La serie FFD entra como feature `ffd_logclose`.

### 7.3 Indicadores técnicos

En pandas puro, todos calculados con información hasta la vela `t` inclusive:

- Retornos logarítmicos rezagados: `ret_1, ret_2, ret_4, ret_13`.
- Volatilidad realizada: desviación de `ret_1` en ventanas 13 y 65.
- `rsi_14`, `macd_diff_12_26_9`, `bb_pctb_20`, `bb_width_20`, `atr_14 / close`.
- Ratios `close / ema_13 - 1`, `close / ema_65 - 1`.
- `volume_z_65`, `hl_range = (high - low) / close`, `vwap_dev` respecto al VWAP acumulado de la sesión.
- `overnight_gap`: `ln(open_first_bar / close_prev_session)`, no nulo solo en la primera vela de cada sesión.
- Calendario: `tod_sin, tod_cos` sobre `bar_in_session`, `dow_sin, dow_cos` sobre el día de la semana, `bars_to_close`.

Un test estructural recalcula los indicadores sobre la serie truncada en `t` y comprueba igualdad en `t`, lo que demuestra ausencia de mirada al futuro.

### 7.4 Features de noticias por vela

Para cada `ts_close` y cada segmento `s` en `{in, off}`, con `score = p_pos - p_neg`:

- `n_{s}`: número de artículos.
- `sent_mean_{s}`: media de `score`, 0 si no hay artículos.
- `known_frac_{s}`: fracción con `time_known = 1`.
- `sent_ewm_{s}`: media exponencial de `sent_mean_{s}` con vida media de 13 velas.

Son 8 columnas. Esta es la diferenciación cuantitativa entre sentimiento en horario operativo y fuera de él en la rama numérica. La diferenciación en la rama semántica está en el embedding de segmento de la Sección 8.2.

### 7.5 Selección mRMR

Variante FCQ. Con `F(j)` el estadístico F de regresión de la feature `j` contra el target y `S` el conjunto ya seleccionado:

```
score(j) = F(j) / mean_{i in S} |corr(x_j, x_i)|
```

Se selecciona iterativamente la feature de mayor `score` hasta `K = 20`. La relevancia `F(j)` es el máximo entre la calculada contra `y1` y contra `y65`. Se ajusta por pliegue solo con filas de entrenamiento, sobre features estandarizadas. `ret_1`, `tod_sin`, `tod_cos`, `dow_sin`, `dow_cos` se incluyen siempre y no cuentan para `K`. La lista se guarda en `artifacts/fold{k}/mrmr_features.json` y como artefacto de MLflow.

### 7.6 Escalado

`StandardScaler` por feature ajustado en el tramo de entrenamiento de cada pliegue, guardado en `artifacts/fold{k}/feature_scaler.pkl`.

## 8. Validación purgada

### 8.1 Pliegues

Cinco bloques de test contiguos, de igual número de velas, que cubren desde la primera vela de 2019 hasta la última de 2023. Entrenamiento con ventana expansiva: todas las velas anteriores al test, menos purga y embargo.

Con `H = 65`, `test_start` la posición de la primera vela de test:

- Purga: se eliminan las muestras de entrenamiento con `t + H >= test_start`.
- Embargo: se eliminan además las muestras con `t + H >= test_start - H`. Equivalente a `train_end = test_start - 2H`.

Validación interna: el último 10 % de las muestras de entrenamiento, con purga de `H` entre entrenamiento y validación.

`purged_cv.py` devuelve para cada pliegue los índices posicionales `train_idx, val_idx, test_idx` y las fechas límite, que se registran como parámetros del run anidado. Un test comprueba que `max(train_idx) + 2H < min(test_idx)` y que no hay solapamiento entre conjuntos.

### 8.2 Dataset y ventanas

Cada muestra `t` produce:

| Tensor | Forma | Contenido |
|---|---|---|
| `x_num` | `(L, K_total)` | Ventana `[t-L+1, t]` de features seleccionadas y escaladas, incluidas las de calendario. `L = 65`. |
| `text_emb` | `(M, 2, K_max, 768)` fp16 | Embeddings de hasta `K_max` artículos por vela y segmento en las últimas `M = 13` velas. `K_in = 8`, `K_off = 32`, `K_max = 32` con relleno. |
| `text_mask` | `(M, 2, K_max)` bool | Posiciones válidas. |
| `text_known` | `(M, 2, K_max)` float | `time_known` por artículo. |
| `y` | `(2,)` | Targets estandarizados. |
| `is_synthetic` | bool | Marca de muestra del GAN. |

Por vela y segmento se conservan los `K_s` artículos más recientes. El `collate_fn` lee del memmap con índices fancy en el worker de CPU y apila; unos 40 MB por lote de 32 en fp16 (`32 * 13 * 2 * 32 * 768 * 2` bytes).

## 9. Modelo híbrido

Dimensión interna `d = 64`, dropout 0.1, 4 cabezas de atención. Todo configurable.

### 9.1 Rama numérica: TFT

1. Embedding por variable: capa lineal `1 -> d` por feature.
2. VSN sobre entradas pasadas: GRN por variable `d -> d`; GRN sobre la concatenación aplanada `K_total * d -> K_total` seguida de softmax, produciendo pesos `v_t` por vela; salida `sum_j v_{t,j} * GRN_j(e_{t,j})`. Sin contexto estático porque hay un solo activo. Los pesos `v_t` se devuelven para registro.
3. LSTM de una capa `d -> d` con GatedAddNorm respecto a la entrada del VSN.
4. Atención multicabeza interpretable: proyecciones de Q y K por cabeza, V compartido entre cabezas, media de cabezas, máscara causal sobre los `L` pasos. GatedAddNorm.
5. GRN posición a posición y GatedAddNorm final con la salida del LSTM.

Salida `H` de forma `(B, L, d)`.

### 9.2 Rama semántica

Para cada `(vela m, segmento s)`:

```
e_k' = LayerNorm(e_k)
s_k  = w^T tanh(W e_k' + b) + beta * time_known_k
alpha = softmax_masked(s)
E    = sum_k alpha_k e_k'
```

Si el bucket está vacío, `E = e_empty`, vector aprendible. Después `T = W_p E + seg_emb[s]`, con `W_p: 768 -> d` y `seg_emb` un embedding aprendible de 2 entradas. Se añade un embedding posicional aprendible sobre `m`. Salida `T` de forma `(B, 2M, d)`.

### 9.3 Fusión TTCA

```
Q = W_Q H          # solo temporal
K = W_K T          # solo texto
V = W_V T          # solo texto
C = softmax(Q K^T / sqrt(d_k)) V      # (B, L, d), multicabeza
g = sigmoid(W_g [H ; C] + b_g)        # (B, L, d), elemento a elemento
F = LayerNorm(H + g * C)
```

Se devuelve `g.mean()` para registro como `text_gate_mean`. Test estructural: con `T` reemplazado por ceros y `b_g` muy negativo, `F` coincide con `LayerNorm(H)`.

### 9.4 Cabezales

`F[:, -1, :]` pasa por una GRN compartida `d -> d` y dos capas lineales `d -> 1`. Salidas `y1_hat`, `y65_hat`.

### 9.5 Pérdida

Huber con `delta = 1` sobre targets estandarizados. Pesos base `w = (1.0, 1.0)`. Uncertainty Weighting con `s_h = log sigma_h^2` inicializados en 0:

```
L = sum_h [ exp(-s_h) * w_h * Huber(y_h_hat, y_h) + 0.5 * s_h ]
```

Las muestras con `is_synthetic = 1` multiplican su término de Huber por `lambda_syn = 0.3`. Se registran `s_1` y `s_65` por época.

## 10. TimeGAN condicional con crítico WGAN-GP

### 10.1 Datos del GAN

Secuencias de longitud `L_g = L + H = 130` velas de las `K_total` features escaladas, tomadas del tramo de entrenamiento del pliegue. Condición `c` de dimensión `d_c = 2*d + 10`: para cada segmento `in` y `off` de la última vela de la ventana ancla, la media de los `[CLS]` de FinBERT de sus artículos (768 dimensiones, vector cero si el bucket está vacío), proyectada a `d` con una capa lineal propia del GAN, más un one-hot del decil de volatilidad realizada a 65 velas de la ventana ancla. Se usa la media y no la agregación por atención de la Sección 9.2 porque el GAN se entrena antes que el modelo híbrido y esa agregación todavía no existe.

### 10.2 Componentes

Todos GRU con dimensión oculta `d_z = 32`:

- Embedder `e: X -> Z`, Recovery `r: Z -> X`.
- Supervisor `s: Z_{1..t} -> Z_{t+1}`.
- Generador `g: (ruido, c) -> Z`.
- Crítico `D: (Z, c) -> R`, sin sigmoide.

### 10.3 Entrenamiento en tres fases

1. Reconstrucción: `min_{e,r} E||X - r(e(X))||^2`.
2. Supervisada: `min_{e,s} E||e(X)_{t+1} - s(e(X)_{1..t})||^2`.
3. Conjunta, alternando `n_critic = 5` pasos de crítico por paso de generador:
   - Crítico: `E[D(g(z,c), c)] - E[D(e(X), c)] + lambda_GP * E[(||grad D(z_hat, c)|| - 1)^2]`, con `z_hat` interpolación uniforme entre real y sintético, `lambda_GP = 10`.
   - Generador: `-E[D(g(z,c), c)] + eta_s * L_supervisada(g) + eta_m * (|mean_real - mean_syn| + |std_real - std_syn|)`, con `eta_s = 1`, `eta_m = 0.1`.
   - Embedder y recovery siguen recibiendo la pérdida de reconstrucción y la supervisada.

Se entrena por pliegue, solo con entrenamiento. Checkpoint en `artifacts/fold{k}/timegan.pt`; si existe y `gan.resume` es verdadero se salta.

### 10.4 Simulación de shocks e inyección

Banco sintético de `N_syn = 4096` secuencias: se muestrea `c` con el one-hot fijado en el decil de volatilidad más alto y los `E` tomados de ventanas ancla del entrenamiento que estén en ese decil. Cada secuencia sintética se decodifica con `r`. Las primeras `L` velas forman `x_num`; los targets se derivan del canal `ret_1` desestandarizado: `y1 = ret_1[L]`, `y65 = sum(ret_1[L : L+65])`, y después se estandarizan con el scaler del pliegue. Los tensores de texto se heredan de la ventana ancla. `is_synthetic = 1`.

Inyección: un `BatchSampler` que en cada lote de tamaño `B` sustituye `round(rho * B)` muestras reales por sintéticas del banco, `rho = 0.15`. Solo en entrenamiento, nunca en validación ni test.

Calidad: score discriminativo (accuracy de un GRU clasificador real contra sintético sobre un split del banco; cercano a 0.5 es mejor) y figura PCA de secuencias reales contra sintéticas, ambos registrados en MLflow.

## 11. Entrenamiento y MLflow

`src/train.py --config configs/colab.yaml [clave=valor ...]`:

1. `mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)`; `mlflow.set_experiment(cfg.mlflow.experiment)`.
2. Run padre: `mlflow.log_params` con la configuración aplanada, tags de commit y de entorno.
3. Carga de `processed/`, `embeddings/`, cálculo de indicadores y features de noticias, targets.
4. Estimación de `d` de FFD sobre el entrenamiento del pliegue 1 si no está cacheada en `artifacts/ffd.json`.
5. Por pliegue `k` de 0 a 4, en run anidado `fold_{k}`:
   - Si existe `artifacts/fold{k}/model_best.pt` y `train.resume`, cargar y saltar al paso de evaluación.
   - Ajustar scalers, mRMR. Registrar lista de features y fechas límite.
   - Entrenar o cargar GAN. Generar banco sintético.
   - Construir datasets y loaders con inyección.
   - AdamW `lr = 1e-3`, `weight_decay = 1e-4`; coseno con warmup de 1 época; AMP en GPU; recorte de gradiente a 1.0; `max_epochs = 30`; early stopping con paciencia 5 sobre la media de Huber de validación de ambos horizontes.
   - Por época registrar con `step = epoch`: `train/huber_h1`, `train/huber_h65`, `train/loss_total`, `val/huber_h1`, `val/mae_h1`, `val/r2_h1`, `val/ic_h1`, `val/diracc_h1`, los mismos con `_h65`, `text_gate_mean`, `uw_s_h1`, `uw_s_h65`, `lr`.
   - Guardar mejor checkpoint, scalers y listas en `artifacts/fold{k}/`; `mlflow.log_artifacts` del directorio.
   - Evaluar en test: métricas `test/*` por horizonte y predicciones fuera de muestra en `artifacts/fold{k}/oos_predictions.parquet`.
   - Figuras: pesos VSN medios por feature, compuerta a lo largo del test, predicción contra real.
6. En el run padre: métricas agregadas `cv/mean_ic_h1`, `cv/std_ic_h1`, y equivalentes para MAE, R2 y acierto direccional en ambos horizontes. Backtest sobre las predicciones fuera de muestra concatenadas; métricas `bt/*` y curva de capital como figura.

Modo smoke: `configs/smoke.yaml` fija `data.synthetic = true`, lo que genera en memoria 3 000 velas de un paseo aleatorio, 500 artículos con embeddings aleatorios y 2 pliegues, `model.d_model = 8`, `train.max_epochs = 1`, `gan.epochs = 1`. Corre en CPU en menos de un minuto y es el test de integración.

## 12. Evaluación y backtest

`metrics.py`: MSE, MAE, R2, IC como Spearman entre predicción y realizado, acierto direccional como fracción de signos coincidentes, todo por horizonte, en unidades desestandarizadas.

`strategy.py`: con `sigma_h` la desviación del target en entrenamiento y `tau = 0.5` configurable, señal `+1` si `y_hat / sigma_h > tau`, `-1` si `< -tau`, `0` en otro caso. Para el horizonte a 1 vela la posición es la señal. Para el horizonte a 65, la exposición en la vela `t` es la media de las señales emitidas en `[t-64, t]`, es decir, posiciones solapadas de igual tamaño.

`engine.py`: retorno de la estrategia `pos_{t-1} * ret_1_t - cost_bps * |pos_t - pos_{t-1}|`, con `cost_bps = 1.0` por unidad de rotación que incluye spread y slippage. Métricas: Sharpe anualizado con `sqrt(13 * 252)`, drawdown máximo, acierto, rotación media, retorno total, y las mismas para comprar y mantener. Devuelve la serie de capital para graficar.

## 13. Visualización

`plots.py` con matplotlib, sin seaborn: curva `d` contra p-valor y correlación; capital de estrategia contra buy-and-hold; predicción contra real por horizonte; barras de importancia VSN; compuerta media en el tiempo; PCA real contra sintético y muestra de trayectorias del GAN. `mlflow_utils.py` guarda cada figura a PNG y llama a `mlflow.log_artifact`.

## 14. Tests

Pytest en CPU con datos sintéticos pequeños. Cada test es determinista con semilla fija.

| Test | Verifica |
|---|---|
| `test_fracdiff.py` | `d = 0` devuelve la serie; `d = 1` iguala la primera diferencia; los pesos decrecen en valor absoluto; la búsqueda devuelve el mínimo `d` con p-valor menor que 0.05 sobre un paseo aleatorio. |
| `test_indicators.py` | Cada indicador en `t` es igual calculado sobre la serie truncada en `t`. |
| `test_alignment.py` | Artículo a las 10:12 ET va a la vela de cierre 10:30 con `in`; a las 17:00 va a la primera vela del día siguiente con `off`; sábado va al lunes; medianoche UTC lleva `time_known = 0` y segmento `off`; cambio de horario de verano; `t < ts_close` siempre. |
| `test_purged_cv.py` | 5 pliegues cronológicos, `max(train) + 2H < min(test)`, sin solapamiento, validación purgada. |
| `test_mrmr.py` | Selecciona una feature plantada correlacionada con el target y no selecciona su copia duplicada. |
| `test_dataset.py` | Formas y máscaras; los índices de artículos respetan `K_in`, `K_off` y son los más recientes. |
| `test_models.py` | Formas de salida del TFT, rama de texto, fusión e híbrido; `g` en `(0, 1)`; aislamiento de roles Q/K/V; pesos VSN suman 1. |
| `test_losses.py` | Uncertainty Weighting: `s_h` cambia tras un paso; `lambda_syn` escala solo muestras sintéticas. |
| `test_timegan.py` | Penalización de gradiente finita y positiva; formas de muestreo; los targets derivados de `ret_1` cuadran con la secuencia. |
| `test_backtest.py` | P&L conocido con señal perfecta y con señal nula; costos restan exactamente. |
| `test_alphavantage.py` | Con respuestas simuladas: CSV válido se cachea; JSON de premium detiene; mes cacheado no se vuelve a pedir. |
| `test_train_smoke.py` | `train.py` con `smoke.yaml` termina, crea un run de MLflow en directorio temporal con métricas de ambos horizontes y checkpoints por pliegue. |

## 15. Notebooks

Ambos comienzan con una celda de Colab: montar Drive, `pip install -r requirements.txt`, `git clone` o `sys.path.append` hacia una copia del repo en Drive, y lectura de `ALPHAVANTAGE_API_KEY` desde `userdata`.

- `exploration.ipynb`: cobertura de velas por año y sesiones con imputación; artículos por vela y por segmento; distribución horaria por publisher y fracción con hora conocida; curva de FFD; ranking mRMR sobre el pliegue 1; ejemplo de alineación.
- `validation.ipynb`: consulta `mlruns` con `mlflow.search_runs`; tabla por pliegue y horizonte; predicción contra real; capital del backtest; compuerta en el tiempo; calidad del GAN.

## 16. Dependencias

`torch`, `transformers`, `huggingface_hub`, `pandas`, `numpy`, `pyarrow`, `statsmodels`, `scipy`, `scikit-learn`, `mlflow`, `pyyaml`, `pandas_market_calendars`, `matplotlib`, `requests`, `python-dotenv`, `tqdm`, `pytest`. Versiones fijadas en `requirements.txt` a las disponibles en Colab en el momento de implementación.

## 17. Configuración

`configs/default.yaml` con secciones `data`, `news`, `features`, `cv`, `model`, `loss`, `gan`, `train`, `backtest`, `mlflow`, cada clave comentada. `colab.yaml` sobreescribe `data.root`, `mlflow.tracking_uri`, `train.batch_size`, `train.amp`. `smoke.yaml` sobreescribe tamaños y `data.synthetic`.

## 18. Riesgos y mitigaciones

- Alpha Vantage intradiario requiere premium. Mitigación: el usuario contratará un mes; el descargador detecta el caso y lo reporta.
- FNSPID puede tener un porcentaje alto de filas sin hora. Mitigación: bandera `time_known` en la agregación y en las features; la exploración cuantifica la proporción.
- Drive gratuito de 15 GB queda ajustado. Mitigación: embeddings en fp16, deduplicación, y opción de reducir `news.max_tokens` o el universo de tickers.
- Sesiones de Colab que se cortan. Mitigación: cada etapa es reanudable y cachea en Drive.
- El GAN sobre 130 pasos puede ser inestable. Mitigación: WGAN-GP, `n_critic = 5`, score discriminativo registrado; `gan.enabled = false` permite entrenar sin inyección para comparar.
- La máquina local solo tiene Python 3.14. Si no hay wheel de torch CPU para esa versión, los tests se ejecutan en Colab con `pytest` desde el repo clonado. La spec no depende de dónde corren.

## 19. Fuera de alcance

GradNorm, fine-tuning de FinBERT, covariables estáticas, membresía histórica del NDX por fecha, extended hours, ejecución en producción o trading en vivo.

## 20. Plan de fases para la implementación

1. Andamiaje: `pyproject.toml`, configs, `config.py`, tests de humo, `.gitignore`, README inicial.
2. Datos numéricos: `calendar.py`, `alphavantage.py`, `ohlcv_loader.py` con tests.
3. Datos semánticos: `nasdaq100.py`, `fnspid.py`, `alignment.py`, `embeddings.py` con tests.
4. Features: `fracdiff.py`, `indicators.py`, `news_features.py`, `targets.py`, `mrmr.py`, `purged_cv.py`, `dataset.py` con tests.
5. Modelos: `layers.py`, `tft.py`, `text_branch.py`, `fusion.py`, `heads.py`, `losses.py`, `hybrid.py` con tests.
6. GAN: `timegan.py` e inyección con tests.
7. Entrenamiento y evaluación: `train.py`, `metrics.py`, `strategy.py`, `engine.py`, `plots.py`, `mlflow_utils.py`, smoke end-to-end.
8. Notebooks y README final con runbook de Colab.
