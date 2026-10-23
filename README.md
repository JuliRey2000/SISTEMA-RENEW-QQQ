# Sistema híbrido multimodal para predicción de retornos de QQQ

Predicción del retorno logarítmico de QQQ a la siguiente vela de 30 minutos (`y1`) y a
5 sesiones (`y65`, 65 velas RTH) con un modelo multitarea que fusiona una rama temporal
(Temporal Fusion Transformer con Redes de Selección de Variables) y una rama semántica
(FinBERT sobre noticias de FNSPID alineadas a la vela exacta), mediante atención cruzada
Text-Time con compuerta. La validación es walk-forward purgada con embargo, y un TimeGAN
condicional con crítico WGAN-GP inyecta shocks sintéticos como regularización. Todo el
entrenamiento se registra en MLflow.

Diseño completo: `docs/superpowers/specs/2026-09-13-qqq-hybrid-multimodal-design.md`.
Plan de implementación: `docs/superpowers/plans/2026-09-13-qqq-hybrid-multimodal.md`.

## Estructura

```
configs/      default.yaml (todos los hiperparámetros), colab.yaml, smoke.yaml
notebooks/    exploration.ipynb, validation.ipynb (generados por build_notebooks.py)
src/data/     Alpha Vantage, calendario RTH, FNSPID, alineación, embeddings FinBERT
src/features/ FFD, indicadores, features de noticias, mRMR, targets, dataset, pipeline
src/models/   TFT, rama de texto, fusión TTCA, cabezales, pérdidas, TimeGAN, trainer
src/evaluation/  purged walk-forward, métricas
src/backtesting/ señal por umbral y motor de P&L
src/visualization/ figuras y utilidades MLflow
src/train.py  entrypoint con el Run de MLflow
tests/        pytest en CPU con datos sintéticos
```

## Instalación local (tests y smoke)

```bash
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m src.train --config configs/smoke.yaml
```

El modo smoke genera datos sintéticos y ejecuta el pipeline completo en CPU en menos de un
minuto. Sus runs quedan en `data/smoke/mlruns`.

## Runbook en Google Colab Pro

1. El repositorio vive en `https://github.com/JuliRey2000/SISTEMA-RENEW-QQQ.git`; la celda de setup lo clona sola. Sin GitHub, copia la carpeta a `MyDrive/qqq_hybrid/repo` y ajusta `REPO_DIR`.
2. En Colab, guarda tu key de Databento en Secretos (icono de la llave) como `DATABENTO_API_KEY`.
3. Ejecuta la celda de setup de cualquiera de los notebooks (monta Drive, clona, instala).
4. Lanza las etapas en orden desde una celda con `!`:

| Paso | Comando | Salida en `MyDrive/qqq_hybrid/` | Tiempo estimado |
|---|---|---|---|
| Costo (opcional) | `python -m src.data.databento --config configs/colab.yaml --cost-only` | Consulta gratuita en USD antes de bajar | 5 s |
| Precios 1m + 30m | `python -m src.data.databento --config configs/colab.yaml` | `raw/nq_1m/`, `raw/nq_30min/` (2015–2026) y `raw/qqq_1m/`, `raw/qqq_30min/` (2018–2026) | 1 a 2 min |
| Rejilla RTH | `python -m src.data.ohlcv_loader --config configs/colab.yaml` | `processed/nq_30min.parquet` (train) y `processed/qqq_30min.parquet` (test OOS) | 1 min |
| FNSPID | `python -m src.data.fnspid --config configs/colab.yaml` | `processed/news_ndx.parquet` | 30 a 60 min (22 GB) |
| Alineación | `python -m src.data.alignment --config configs/colab.yaml` | `processed/news_aligned.parquet` | 1 min |
| Embeddings | `python -m src.data.embeddings --config configs/colab.yaml` | `embeddings/cls_fp16.npy`, `probs.parquet` | 20 min (A100) a 2 h (T4) |
| Entrenamiento | `python -m src.train --config configs/colab.yaml` | `artifacts/`, `mlruns/` (entrena en `NQ`, evalúa OOS en `QQQ`) | 1 a 3 h |

Al empezar el entrenamiento, `embeddings/cls_fp16.npy` se copia una vez al disco local de la
sesión (`data.emb_local_cache`, `/content/emb_cache` en `colab.yaml`) y se mapea desde ahí: cada
muestra lo indexa en cientos de filas al azar, y leerlas por Drive FUSE en cada acceso dominaría
el tiempo de una época. Con `emb_local_cache: null` se mapea directamente desde `data.root`.

Cada etapa es reanudable. `train.py` reutiliza el modelo y el GAN ya entrenados de un pliegue
solo si el marcador `.done` del artefacto guarda exactamente la huella sha256 con la que se
generó. Esa huella cubre los datos, el corte temporal del pliegue, las features seleccionadas y
los parámetros relevantes: si cambia cualquiera de ellos, o si falta el marcador, el pliegue se
reentrena entero desde cero.

Con el mismo mecanismo se cachea `artifacts/ffd.json`, el `d` de la diferenciación fraccional estimado sobre el entrenamiento del pliegue 1.
Y `features/candle_mean_cls.npy`, las medias `[CLS]` por vela que condicionan el GAN, que se recalculan si cambian `k_in`, `k_off` o los embeddings.
Ambos viven en la misma raíz persistente que los pliegues, así que una sesión de Colab cortada continúa donde la dejaste.

Ablación sin inyección sintética: `python -m src.train --config configs/colab.yaml gan.enabled=false`.

Para ver MLflow en Colab con un túnel, ejecuta:

```
!MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri /content/drive/MyDrive/qqq_hybrid/mlruns
```

o sincroniza la carpeta `mlruns/` a tu máquina y ejecuta en Windows PowerShell:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"; mlflow ui --backend-store-uri ./mlruns
```

o en Git Bash / Linux:

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns
```

MLflow 3.16 puso el disk store en modo mantenimiento; el proyecto lo mantiene porque los runs residen en Drive.

## Metodología en breve

- **Alineación intradiaria.** Cada artículo va a la primera vela cuyo cierre es posterior a su
  publicación. Segmento `in` si cae dentro de la vela (9:30 a 16:00 ET), `off` en cualquier
  otro caso. Las filas sin hora se marcan `time_known = 0`. Invariante: `ts_utc < ts_close`.
- **FFD.** `w_0 = 1`, `w_k = -w_{k-1} (d - k + 1) / k`, truncado en `|w_k| < 1e-4`; se elige el
  mínimo `d` con ADF `p < 0.05` sobre el entrenamiento del pliegue 1.
- **mRMR FCQ.** Relevancia por estadístico F (máximo sobre ambos horizontes), redundancia por
  correlación absoluta media, selección iterativa por cociente.
- **Purga y embargo.** `train_end = test_start - 2H`; validación interna con purga de `H`.
- **TFT.** Embedding por variable, VSN con pesos softmax, LSTM causal, atención interpretable.
- **Texto.** `alpha = softmax(w^T tanh(W e) + beta * time_known)`, `E = sum alpha_k e_k`, embedding
  de segmento y de posición.
- **TTCA.** `Q = W_Q H`, `K = W_K T`, `V = W_V T`, `g = sigmoid(W_g [H; C])`, `F = LN(H + g * C)`.
- **MTL.** `L = sum_h [exp(-s_h) w_h Huber + s_h / 2]`, muestras sintéticas con `lambda_syn`.
- **TimeGAN cWGAN-GP.** Autoencoder, supervisor, generador y crítico GRU; penalización de
  gradiente `lambda_GP = 10`; condición = medias `[CLS]` in/off + decil de volatilidad; los
  shocks se muestrean en el decil superior e inyectan al 15 % de cada lote.
- **Backtest.** Señal `+1/-1/0` por umbral sobre `y_hat / sigma`, exposición solapada para `h65`,
  1 pb por unidad de rotación, Sharpe con `sqrt(13 * 252)`.

## Notas de compatibilidad

- Windows: usa rutas simples para `mlflow.tracking_uri` (sin `file:`), como en `smoke.yaml`.
- pandas 2.2 (Colab) y 3.x (local) son compatibles; los timestamps se convierten con
  `.dt.as_unit("ns")` antes de pasar a enteros.
- La penalización de gradiente del crítico desactiva cuDNN en ese forward porque la GRU de
  cuDNN no admite doble backward.

## Fuera de alcance

GradNorm, fine-tuning de FinBERT, covariables estáticas, membresía histórica del NDX por
fecha, extended hours y ejecución en vivo.
