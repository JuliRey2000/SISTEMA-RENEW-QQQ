# Plan de implementación: sistema híbrido multimodal QQQ

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir el sistema completo de la spec: ingesta Alpha Vantage y FNSPID, alineación intradiaria, FFD + mRMR, purged walk-forward, TFT + FinBERT + TTCA con gate, MTL con Uncertainty Weighting, TimeGAN cWGAN-GP con inyección, entrenamiento con MLflow, backtest, tests, notebooks y README.

**Architecture:** Paquete Python `src/` en PyTorch puro, sin Lightning. Cada etapa de datos escribe parquet o memmap bajo `data_root` (Drive en Colab). El entrypoint `src/train.py` abre un run padre de MLflow y un run anidado por pliegue. Un modo `smoke` con datos sintéticos permite correr todo en CPU en menos de un minuto y es el test de integración.

**Tech Stack:** Python >= 3.10, torch, transformers, huggingface_hub, pandas, numpy, pyarrow, statsmodels, scipy, scikit-learn, mlflow, pyyaml, pandas_market_calendars, matplotlib, requests, python-dotenv, tqdm, pytest, nbformat.

**Spec:** `docs/superpowers/specs/2026-09-13-qqq-hybrid-multimodal-design.md`

## Global Constraints

- Idioma: comentarios, docstrings, README y mensajes de log en español; identificadores en inglés.
- Estructura de directorios exactamente la de la Sección 4 de la spec. Se añaden solo estos archivos no listados allí, todos dentro de carpetas existentes: `src/data/synthetic.py`, `src/features/pipeline.py`, `src/models/trainer.py`, `tests/conftest.py`, `notebooks/__init__.py`, `notebooks/build_notebooks.py`.
- Horizontes: `y1 = ln(C_{t+1}/C_t)`, `y65 = ln(C_{t+65}/C_t)`. `H = 65`, `L = 65`, `M = 13`, `K_in = 8`, `K_off = 32`.
- Vela identificada por su timestamp de **cierre** `ts_close` en `America/New_York`. Solo RTH, 13 velas por sesión regular.
- Invariante de no fuga: todo artículo se adjunta a una vela con `ts_close > ts_utc`.
- Purga y embargo: `max(train_idx) + 2H < min(test_idx)`.
- FinBERT: `ProsusAI/finbert`, congelado, `[CLS]` de la última capa, 768 dims, fp16 en memmap.
- La API key de Alpha Vantage se lee solo de la variable de entorno `ALPHAVANTAGE_API_KEY` o de `.env`. Nunca en código ni en YAML.
- Compatibilidad pandas 2.2 (Colab) y pandas 3.x (local). No usar asignación encadenada; usar `.dt.as_unit("ns")` antes de convertir timestamps a int64.
- Tests: `pytest -q` en CPU con datos sintéticos y semilla fija. Cada tarea termina con la suite completa en verde.
- Todos los commits terminan con estas dos líneas de atribución:
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys
  ```
- Comandos de shell escritos para Git Bash en Windows. El intérprete local es `.venv/Scripts/python.exe` (abreviado `PY` abajo); en Colab es `python`.
- Nunca commitear `data/`, `mlruns/`, `.env`, parquets, memmaps ni checkpoints (ya cubiertos por `.gitignore`).

---

## Mapa de archivos

| Archivo | Responsabilidad | Tarea |
|---|---|---|
| `pyproject.toml`, `requirements.txt`, `.env.example`, `README.md` | Empaquetado, dependencias, plantilla de secretos, runbook | 1, 26 |
| `configs/default.yaml`, `configs/colab.yaml`, `configs/smoke.yaml` | Hiperparámetros y overrides | 1 |
| `src/config.py` | Carga YAML, overrides, acceso por atributo, rutas de datos | 1 |
| `tests/conftest.py` | Fixtures: rejilla RTH pequeña, OHLCV sintético | 2 |
| `src/data/calendar.py` | Rejilla RTH de cierres de vela | 2 |
| `src/data/alphavantage.py` | Descarga mensual cacheada e idempotente | 3 |
| `src/data/ohlcv_loader.py` | Unión, autodetección de etiqueta, reindexado e imputación | 4 |
| `src/data/nasdaq100.py` | Lista de tickers del NDX 2015-2023 | 5 |
| `src/data/fnspid.py` | Descarga, filtrado por chunks, deduplicación | 5 |
| `src/data/alignment.py` | Artículo -> vela y segmento | 6 |
| `src/data/embeddings.py` | FinBERT -> memmap `[CLS]` + probabilidades | 7 |
| `src/features/fracdiff.py` | FFD y búsqueda de `d` | 8 |
| `src/features/indicators.py` | Indicadores técnicos causales | 9 |
| `src/features/news_features.py` | 8 features escalares in/off por vela | 10 |
| `src/features/targets.py` | Targets y `TargetScaler` | 10 |
| `src/features/mrmr.py` | mRMR FCQ | 11 |
| `src/evaluation/purged_cv.py` | Pliegues walk-forward purgados | 12 |
| `src/features/dataset.py` | Índice de artículos, `HybridDataset`, `MixedBatchSampler`, `SyntheticBank` | 13 |
| `src/models/layers.py` | GLU, GRN, GateAddNorm | 14 |
| `src/models/tft.py` | VSN, LSTM, atención interpretable, `TFTEncoder` | 15 |
| `src/models/text_branch.py` | Agregación por atención y `TextBranch` | 16 |
| `src/models/fusion.py` | TTCA con gate | 17 |
| `src/models/heads.py`, `src/models/losses.py`, `src/models/hybrid.py` | Cabezales, pérdida MTL, ensamblado | 18 |
| `src/models/timegan.py` | TimeGAN condicional con crítico WGAN-GP, muestreo, score discriminativo | 19 |
| `src/evaluation/metrics.py`, `src/backtesting/strategy.py`, `src/backtesting/engine.py` | Métricas y backtest | 20 |
| `src/visualization/plots.py`, `src/visualization/mlflow_utils.py` | Figuras y registro en MLflow | 21 |
| `src/data/synthetic.py`, `src/features/pipeline.py` | Bundle sintético y preparación de features por pliegue | 22 |
| `src/models/trainer.py` | Bucle de entrenamiento por pliegue y predicción | 23 |
| `src/train.py` | Entrypoint con run de MLflow, GAN, CV, backtest | 24 |
| `notebooks/build_notebooks.py`, `notebooks/*.ipynb` | Generación de notebooks Colab | 25 |

---

## Fase 1: Andamiaje

### Task 1: Empaquetado, configuración y entorno local

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.env.example`, `README.md`
- Create: `configs/default.yaml`, `configs/colab.yaml`, `configs/smoke.yaml`
- Create: `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py`, `src/models/__init__.py`, `src/backtesting/__init__.py`, `src/evaluation/__init__.py`, `src/visualization/__init__.py`
- Create: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `load_config(path: str | Path, overrides: list[str] | None = None, base_path: str | Path = "configs/default.yaml") -> Config`. `Config` permite `cfg.model.d_model`, `cfg["model"]`, `cfg.get("x", default)`, `cfg.to_dict()`, `cfg.to_flat_dict()`. `data_paths(cfg: Config) -> DataPaths` con atributos `root, raw_dir, processed_ohlcv, news_ndx, news_aligned, emb_dir, emb_cls, emb_probs, emb_progress, features_dir, artifacts_dir, ffd_json` (todos `Path`) y método `fold_dir(k: int) -> Path`.

- [ ] **Step 1: Crear el entorno virtual local e instalar torch CPU**

```bash
cd "/c/Users/Steba/SISTEMA HIBRIDO RENEW 092026"
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Esperado: `Successfully installed torch-2.14.0+cpu ...` (o superior). Si fallara por falta de wheel, anotar el error y continuar; los tests se ejecutarán en Colab.

- [ ] **Step 2: Escribir `requirements.txt`**

```text
# Versiones mínimas compatibles con Colab (2026) y con Python 3.14 local.
# torch se instala aparte: en Colab ya viene con CUDA; en local usar el índice CPU.
torch>=2.4
transformers>=4.56
huggingface_hub>=0.25
pandas>=2.2
numpy>=1.26
pyarrow>=15
statsmodels>=0.14
scipy>=1.12
scikit-learn>=1.4
mlflow>=2.15
pyyaml>=6.0
pandas_market_calendars>=4.4
matplotlib>=3.8
requests>=2.31
python-dotenv>=1.0
tqdm>=4.66
pytest>=8.0
nbformat>=5.10
```

- [ ] **Step 3: Escribir `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "qqq_hybrid"
version = "0.1.0"
description = "Sistema híbrido multimodal (TFT + FinBERT + TTCA + cWGAN-GP) para predecir retornos intradiarios de QQQ"
requires-python = ">=3.10"
dependencies = []

[tool.setuptools.packages.find]
include = ["src*"]

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
addopts = "-q"
filterwarnings = ["ignore::DeprecationWarning", "ignore::FutureWarning"]
markers = ["slow: tests que descargan modelos o datos reales"]
```

- [ ] **Step 4: Escribir `.env.example` y los `__init__.py`**

`.env.example`:
```text
# Copia este archivo a .env y pon tu key. .env está en .gitignore.
ALPHAVANTAGE_API_KEY=TU_KEY_AQUI
```

Crear `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py`, `src/models/__init__.py`, `src/backtesting/__init__.py`, `src/evaluation/__init__.py`, `src/visualization/__init__.py`, cada uno con una sola línea:

```python
"""Paquete del sistema híbrido multimodal QQQ."""
```

- [ ] **Step 5: Escribir `configs/default.yaml`**

```yaml
# Configuración por defecto. Cada clave está comentada. Los demás YAML de configs/
# se aplican como overrides parciales sobre este archivo.

data:
  root: ./data                 # raíz de datos persistentes (Drive en Colab)
  symbol: QQQ
  interval: 30min
  start: "2015-01-01"
  end: "2023-12-31"
  bar_minutes: 30
  bar_label: auto              # auto | start | end: cómo etiqueta el proveedor la vela
  request_sleep_s: 1.0         # espaciado entre llamadas a Alpha Vantage
  synthetic: false             # true -> bundle sintético en memoria (modo smoke)
  synthetic_n_bars: 3000
  synthetic_n_articles: 500
  synthetic_start: "2021-01-04"

news:
  hf_repo: Zihan1004/FNSPID
  hf_file: Stock_news/nasdaq_exteral_data.csv
  chunksize: 200000
  max_chars: 1000              # título + resumen truncados antes de tokenizar
  finbert_model: ProsusAI/finbert
  max_tokens: 128
  embed_batch_size: 256
  block_size: 50000            # bloque de reanudación de embeddings
  k_in: 8                      # artículos máximos por vela en horario
  k_off: 32                    # artículos máximos por vela fuera de horario
  text_window: 13              # M: velas con texto en cada muestra

features:
  ffd_tau: 1.0e-4
  ffd_d_step: 0.05
  ffd_pvalue: 0.05
  mrmr_k: 20
  always_include: [ret_1, tod_sin, tod_cos, dow_sin, dow_cos]
  news_halflife: 13

cv:
  n_folds: 5
  test_start: "2019-01-01"
  horizon_long: 65             # H
  lookback: 65                 # L
  val_frac: 0.10

model:
  d_model: 64
  n_heads: 4
  dropout: 0.1
  d_att_text: 128
  d_emb: 768

loss:
  delta: 1.0
  base_weights: [1.0, 1.0]
  lambda_syn: 0.3

gan:
  enabled: true
  resume: true
  d_z: 32
  hidden: 32
  d_noise: 32
  d_cond_proj: 64
  n_vol_bins: 10
  shock_bin: 9                 # decil superior de volatilidad
  n_critic: 5
  lambda_gp: 10.0
  eta_supervised: 1.0
  eta_moment: 0.1
  epochs_ae: 20
  epochs_sup: 20
  epochs_joint: 50
  batch_size: 128
  lr: 1.0e-3
  max_train_sequences: 8192
  n_synthetic: 4096
  rho: 0.15
  disc_epochs: 5

train:
  seed: 42
  batch_size: 32
  lr: 1.0e-3
  weight_decay: 1.0e-4
  max_epochs: 30
  warmup_epochs: 1
  patience: 5
  grad_clip: 1.0
  amp: true
  num_workers: 2
  resume: true

backtest:
  tau: 0.5
  cost_bps: 1.0
  bars_per_year: 3276          # 13 * 252

mlflow:
  tracking_uri: file:./data/mlruns
  experiment: qqq_hybrid
  run_name: hybrid_cv
```

- [ ] **Step 6: Escribir `configs/colab.yaml` y `configs/smoke.yaml`**

`configs/colab.yaml`:
```yaml
# Overrides para Google Colab Pro con Drive montado.
data:
  root: /content/drive/MyDrive/qqq_hybrid
train:
  batch_size: 64
  amp: true
  num_workers: 2
mlflow:
  tracking_uri: file:/content/drive/MyDrive/qqq_hybrid/mlruns
```

`configs/smoke.yaml`:
```yaml
# Overrides para el modo smoke: todo en CPU con datos sintéticos, < 1 minuto.
data:
  root: ./data/smoke
  synthetic: true
  synthetic_n_bars: 3000
  synthetic_n_articles: 500
  synthetic_start: "2021-01-04"
news:
  k_in: 4
  k_off: 8
  text_window: 5
features:
  mrmr_k: 6
cv:
  n_folds: 2
  test_start: "2021-09-01"
  lookback: 20
model:
  d_model: 8
  n_heads: 2
  d_att_text: 8
gan:
  d_z: 8
  hidden: 8
  d_noise: 8
  d_cond_proj: 8
  epochs_ae: 1
  epochs_sup: 1
  epochs_joint: 1
  batch_size: 32
  max_train_sequences: 256
  n_synthetic: 64
  disc_epochs: 1
train:
  batch_size: 16
  max_epochs: 1
  warmup_epochs: 0
  amp: false
  num_workers: 0
mlflow:
  tracking_uri: ./data/smoke/mlruns   # ruta simple (sin esquema file:) para que funcione igual en Windows y Linux
  experiment: qqq_hybrid_smoke
```

- [ ] **Step 7: Escribir el test de configuración**

`tests/test_config.py`:
```python
"""Tests de carga de configuración y overrides."""
from pathlib import Path

from src.config import Config, data_paths, load_config


def test_default_config_loads_and_exposes_attributes():
    cfg = load_config("configs/default.yaml")
    assert cfg.model.d_model == 64
    assert cfg.cv.horizon_long == 65
    assert cfg["train"]["batch_size"] == 32


def test_partial_yaml_overrides_default():
    cfg = load_config("configs/smoke.yaml")
    assert cfg.data.synthetic is True
    assert cfg.model.d_model == 8
    # claves no tocadas por smoke conservan el valor por defecto
    assert cfg.features.ffd_tau == 1.0e-4


def test_cli_overrides_are_typed():
    cfg = load_config("configs/default.yaml", overrides=["model.d_model=16", "train.amp=false", "data.root=/tmp/x"])
    assert cfg.model.d_model == 16
    assert cfg.train.amp is False
    assert cfg.data.root == "/tmp/x"


def test_flat_dict_has_dotted_keys():
    cfg = load_config("configs/default.yaml")
    flat = cfg.to_flat_dict()
    assert flat["model.d_model"] == 64
    assert flat["loss.base_weights"] == "[1.0, 1.0]"


def test_data_paths_are_under_root(tmp_path):
    cfg = load_config("configs/default.yaml", overrides=[f"data.root={tmp_path.as_posix()}"])
    p = data_paths(cfg)
    assert p.root == Path(tmp_path)
    assert p.processed_ohlcv == Path(tmp_path) / "processed" / "qqq_30min.parquet"
    assert p.fold_dir(3) == Path(tmp_path) / "artifacts" / "fold3"
    assert isinstance(cfg, Config)
```

- [ ] **Step 8: Instalar dependencias, ejecutar el test y verificar que falla**

Run: `.venv/Scripts/python.exe -m pip install -r requirements.txt && .venv/Scripts/python.exe -m pytest tests/test_config.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.config'`

- [ ] **Step 9: Escribir `src/config.py`**

```python
"""Carga de configuración YAML con overrides por archivo y por línea de comandos.

`configs/default.yaml` define todas las claves. Otros YAML de `configs/` son
overrides parciales que se fusionan en profundidad sobre el default. Los
overrides de CLI usan notación punto: `model.d_model=16`. El valor se parsea
con YAML para conservar tipos (int, float, bool, listas).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class Config:
    """Acceso por atributo a un diccionario anidado: `cfg.model.d_model`."""

    def __init__(self, data: dict[str, Any]):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name not in data:
            raise AttributeError(f"Clave de configuración inexistente: {name}")
        value = data[name]
        return Config(value) if isinstance(value, dict) else value

    def __getitem__(self, name: str) -> Any:
        return getattr(self, name)

    def __contains__(self, name: str) -> bool:
        return name in object.__getattribute__(self, "_data")

    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name) if name in self else default

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(object.__getattribute__(self, "_data"))

    def to_flat_dict(self, prefix: str = "") -> dict[str, Any]:
        """Aplana a claves con punto. Las listas se convierten a str para MLflow."""
        flat: dict[str, Any] = {}
        for key, value in object.__getattribute__(self, "_data").items():
            full = f"{prefix}{key}"
            if isinstance(value, dict):
                flat.update(Config(value).to_flat_dict(prefix=f"{full}."))
            elif isinstance(value, list):
                flat[full] = str(value)
            else:
                flat[full] = value
        return flat

    def __repr__(self) -> str:
        return f"Config({object.__getattribute__(self, '_data')!r})"


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusión en profundidad: los dicts se combinan, los escalares se reemplazan."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(f"Override inválido, se esperaba clave=valor: {item}")
    key, raw = item.split("=", 1)
    return key.strip().split("."), yaml.safe_load(raw.strip())


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    base_path: str | Path = "configs/default.yaml",
) -> Config:
    """Carga default + YAML parcial + overrides CLI, en ese orden de precedencia."""
    with open(base_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if Path(path).resolve() != Path(base_path).resolve():
        with open(path, encoding="utf-8") as fh:
            data = _deep_update(data, yaml.safe_load(fh) or {})
    for item in overrides or []:
        keys, value = _parse_override(item)
        node = data
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return Config(data)


@dataclass(frozen=True)
class DataPaths:
    """Rutas de todo lo persistente bajo `data.root` (Sección 3 de la spec)."""

    root: Path

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw" / "qqq_30min"

    @property
    def processed_ohlcv(self) -> Path:
        return self.root / "processed" / "qqq_30min.parquet"

    @property
    def news_ndx(self) -> Path:
        return self.root / "processed" / "news_ndx.parquet"

    @property
    def news_aligned(self) -> Path:
        return self.root / "processed" / "news_aligned.parquet"

    @property
    def emb_dir(self) -> Path:
        return self.root / "embeddings"

    @property
    def emb_cls(self) -> Path:
        return self.emb_dir / "cls_fp16.npy"

    @property
    def emb_probs(self) -> Path:
        return self.emb_dir / "probs.parquet"

    @property
    def emb_progress(self) -> Path:
        return self.emb_dir / "progress.json"

    @property
    def features_dir(self) -> Path:
        return self.root / "features"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def ffd_json(self) -> Path:
        return self.artifacts_dir / "ffd.json"

    def fold_dir(self, k: int) -> Path:
        return self.artifacts_dir / f"fold{k}"


def data_paths(cfg: Config) -> DataPaths:
    return DataPaths(root=Path(cfg.data.root))
```

- [ ] **Step 10: Ejecutar el test y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_config.py -v`
Expected: 5 PASSED

- [ ] **Step 11: README inicial y commit**

`README.md` (se completa en la Tarea 26):
```markdown
# Sistema híbrido multimodal QQQ

Predicción de retornos de QQQ a 1 y 65 velas de 30 minutos con TFT + FinBERT + fusión
TTCA + TimeGAN cWGAN-GP. Diseño en `docs/superpowers/specs/`. Runbook en construcción.
```

```bash
git add pyproject.toml requirements.txt .env.example README.md configs src/__init__.py src/*/__init__.py src/config.py tests/test_config.py
git commit -m "feat: andamiaje del paquete, configs YAML y cargador de configuración

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 2: Datos numéricos

### Task 2: Calendario NYSE y rejilla RTH

**Files:**
- Create: `src/data/calendar.py`
- Create: `tests/conftest.py`
- Test: `tests/test_calendar.py`

**Interfaces:**
- Produces: `NY_TZ = "America/New_York"`; `build_rth_grid(start: str, end: str, bar_minutes: int = 30) -> pd.DataFrame` con columnas `ts_close` (datetime tz NY), `session_date` (object `datetime.date`), `bar_in_session` (int8, 0..12), `bars_in_session` (int8). Ordenado por `ts_close`, sin duplicados.
- Produces (conftest): fixture `grid_2021q1` (rejilla 2021-01-04 a 2021-03-31); función `make_synthetic_ohlcv(grid, seed=0, vol=0.002) -> pd.DataFrame` y fixture `synthetic_ohlcv` con el esquema de `processed/qqq_30min.parquet` (columnas de la rejilla + `open, high, low, close, volume, imputed`).

- [ ] **Step 1: Escribir el test**

`tests/test_calendar.py`:
```python
"""Tests de la rejilla RTH de 30 minutos."""
from src.data.calendar import NY_TZ, build_rth_grid


def test_regular_session_has_13_bars_from_1000_to_1600():
    grid = build_rth_grid("2023-11-20", "2023-11-20")
    assert len(grid) == 13
    times = grid["ts_close"].dt.strftime("%H:%M").tolist()
    assert times[0] == "10:00" and times[-1] == "16:00"
    assert grid["bar_in_session"].tolist() == list(range(13))
    assert (grid["bars_in_session"] == 13).all()
    assert str(grid["ts_close"].dt.tz) == NY_TZ


def test_early_close_day_has_7_bars():
    # Viernes tras Acción de Gracias 2023: cierre 13:00
    grid = build_rth_grid("2023-11-24", "2023-11-24")
    assert len(grid) == 7
    assert grid["ts_close"].dt.strftime("%H:%M").iloc[-1] == "13:00"
    assert (grid["bars_in_session"] == 7).all()


def test_holiday_and_weekend_are_absent():
    grid = build_rth_grid("2023-11-22", "2023-11-27")
    days = sorted({str(d) for d in grid["session_date"]})
    assert days == ["2023-11-22", "2023-11-24", "2023-11-27"]


def test_grid_is_sorted_and_unique():
    grid = build_rth_grid("2021-01-04", "2021-01-15")
    assert grid["ts_close"].is_monotonic_increasing
    assert grid["ts_close"].is_unique
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_calendar.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.data.calendar'`

- [ ] **Step 3: Escribir `src/data/calendar.py`**

```python
"""Calendario NYSE y rejilla de velas RTH.

Cada vela se identifica por su timestamp de CIERRE (`ts_close`) en
America/New_York. Una sesión regular produce 13 velas de 30 minutos con cierres
10:00, 10:30, ..., 16:00. Los cierres anticipados (13:00) producen 7 velas.
"""
from __future__ import annotations

import pandas as pd
import pandas_market_calendars as pmc

NY_TZ = "America/New_York"


def build_rth_grid(start: str, end: str, bar_minutes: int = 30) -> pd.DataFrame:
    """Construye la rejilla de cierres de vela RTH entre dos fechas inclusive."""
    calendar = pmc.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=start, end_date=end)
    step = pd.Timedelta(minutes=bar_minutes)
    rows: list[tuple] = []
    for session_ts, row in schedule.iterrows():
        open_ny = row["market_open"].tz_convert(NY_TZ)
        close_ny = row["market_close"].tz_convert(NY_TZ)
        closes = pd.date_range(open_ny + step, close_ny, freq=step)
        n_bars = len(closes)
        session_date = pd.Timestamp(session_ts).date()
        for i, ts in enumerate(closes):
            rows.append((ts, session_date, i, n_bars))
    grid = pd.DataFrame(rows, columns=["ts_close", "session_date", "bar_in_session", "bars_in_session"])
    grid["ts_close"] = pd.to_datetime(grid["ts_close"]).dt.tz_convert(NY_TZ)
    grid["bar_in_session"] = grid["bar_in_session"].astype("int8")
    grid["bars_in_session"] = grid["bars_in_session"].astype("int8")
    return grid.sort_values("ts_close").reset_index(drop=True)
```

- [ ] **Step 4: Escribir `tests/conftest.py`**

```python
"""Fixtures compartidas: rejilla RTH pequeña y OHLCV sintético con su esquema."""
import numpy as np
import pandas as pd
import pytest

from src.data.calendar import build_rth_grid


@pytest.fixture(scope="session")
def grid_2021q1() -> pd.DataFrame:
    return build_rth_grid("2021-01-04", "2021-03-31")


def make_synthetic_ohlcv(grid: pd.DataFrame, seed: int = 0, vol: float = 0.002) -> pd.DataFrame:
    """Paseo aleatorio en log-precio sobre la rejilla, con el esquema de processed/qqq_30min.parquet."""
    rng = np.random.default_rng(seed)
    n = len(grid)
    log_close = np.log(300.0) + np.cumsum(rng.normal(0.0, vol, n))
    close = np.exp(log_close)
    open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0, vol / 4, n))
    spread = np.abs(rng.normal(0, vol, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.lognormal(mean=13.0, sigma=0.4, size=n).astype("int64")
    df = grid.copy()
    df["open"], df["high"], df["low"], df["close"], df["volume"] = open_, high, low, close, volume
    df["imputed"] = False
    return df


@pytest.fixture
def synthetic_ohlcv(grid_2021q1) -> pd.DataFrame:
    return make_synthetic_ohlcv(grid_2021q1)
```

- [ ] **Step 5: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_calendar.py -v`
Expected: 4 PASSED

- [ ] **Step 6: Commit**

```bash
git add src/data/calendar.py tests/conftest.py tests/test_calendar.py
git commit -m "feat(data): rejilla RTH de 30 min con calendario NYSE y fixtures de test

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 3: Descarga mensual de Alpha Vantage

**Files:**
- Create: `src/data/alphavantage.py`
- Test: `tests/test_alphavantage.py`

**Interfaces:**
- Produces: `classify_response(text: str) -> str` en `{"csv", "premium_endpoint", "rate_limit", "other"}`; `parse_csv(text: str) -> pd.DataFrame` con columnas `timestamp` (datetime naive, hora de Nueva York), `open, high, low, close, volume`, orden ascendente; `month_range(start: str, end: str) -> list[str]` como `["2015-01", ...]`; `make_http_fetch(api_key: str, interval: str = "30min") -> FetchFn` donde `FetchFn = Callable[[str, str], str]` recibe `(symbol, month)`; `download_range(symbol, start, end, out_dir: Path, fetch: FetchFn, sleep_s: float = 1.0, sleep_fn=time.sleep) -> DownloadReport` con campos `completed, skipped, pending: list[str]` y `stop_reason: str | None`; `load_api_key() -> str`; `main(argv=None)`.

- [ ] **Step 1: Escribir el test con respuestas simuladas**

`tests/test_alphavantage.py`:
```python
"""Tests del descargador con respuestas simuladas (sin red)."""
import pandas as pd
import pytest

from src.data.alphavantage import CSV_COLUMNS, classify_response, download_range, month_range, parse_csv

CSV_OK = (
    "timestamp,open,high,low,close,volume\n"
    "2023-06-01 10:30:00,1.5,2.0,1.0,1.2,80\n"
    "2023-06-01 10:00:00,1.0,2.0,0.5,1.5,100\n"
)
PREMIUM = '{"Information": "Thank you for using Alpha Vantage! This is a premium endpoint. You may subscribe..."}'
RATE = '{"Information": "Thank you for using Alpha Vantage! ... free key rate limit (25 requests per day) ..."}'


def test_classify_response_kinds():
    assert classify_response(CSV_OK) == "csv"
    assert classify_response(PREMIUM) == "premium_endpoint"
    assert classify_response(RATE) == "rate_limit"
    assert classify_response('{"Error Message": "Invalid API call"}') == "other"


def test_parse_csv_sorts_ascending_and_keeps_columns():
    df = parse_csv(CSV_OK)
    assert list(df.columns) == CSV_COLUMNS
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].iloc[0] == pd.Timestamp("2023-06-01 10:00:00")


def test_month_range_inclusive():
    assert month_range("2023-06-01", "2023-08-31") == ["2023-06", "2023-07", "2023-08"]


def test_csv_months_are_cached_as_parquet(tmp_path):
    report = download_range("QQQ", "2023-06-01", "2023-07-31", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=0)
    assert report.completed == ["2023-06", "2023-07"]
    assert report.stop_reason is None
    df = pd.read_parquet(tmp_path / "2023-06.parquet")
    assert list(df.columns) == CSV_COLUMNS and len(df) == 2


def test_premium_response_stops_cleanly_without_writing(tmp_path):
    calls = []

    def fetch(symbol, month):
        calls.append(month)
        return PREMIUM

    report = download_range("QQQ", "2023-06-01", "2023-08-31", tmp_path, fetch=fetch, sleep_s=0)
    assert report.stop_reason == "premium_endpoint"
    assert report.pending == ["2023-06", "2023-07", "2023-08"]
    assert calls == ["2023-06"]
    assert list(tmp_path.glob("*.parquet")) == []


def test_cached_month_is_not_refetched(tmp_path):
    download_range("QQQ", "2023-06-01", "2023-06-30", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=0)

    def fetch_must_not_be_called(symbol, month):
        raise AssertionError("no debe pedir un mes ya cacheado")

    report = download_range("QQQ", "2023-06-01", "2023-06-30", tmp_path, fetch=fetch_must_not_be_called, sleep_s=0)
    assert report.skipped == ["2023-06"] and report.completed == []


def test_sleep_is_called_between_calls(tmp_path):
    sleeps = []
    download_range("QQQ", "2023-06-01", "2023-08-31", tmp_path, fetch=lambda s, m: CSV_OK, sleep_s=1.5, sleep_fn=sleeps.append)
    assert sleeps == [1.5, 1.5]
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_alphavantage.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.data.alphavantage'`

- [ ] **Step 3: Escribir `src/data/alphavantage.py`**

```python
"""Descarga mensual del histórico intradiario de Alpha Vantage.

Una llamada por mes (`month=YYYY-MM`, `outputsize=full`, `extended_hours=false`,
`adjusted=true`), cacheada como parquet en `raw/qqq_30min/YYYY-MM.parquet`.
El proceso es idempotente: los meses ya cacheados no se piden. Cuando la API
responde JSON en vez de CSV se clasifica el motivo (endpoint premium, límite
de peticiones u otro) y se termina limpiamente informando qué meses faltan.

Uso: python -m src.data.alphavantage --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from src.config import data_paths, load_config

BASE_URL = "https://www.alphavantage.co/query"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
FetchFn = Callable[[str, str], str]  # (symbol, "YYYY-MM") -> texto de la respuesta


@dataclass
class DownloadReport:
    completed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    stop_reason: str | None = None


def classify_response(text: str) -> str:
    """Distingue CSV válido de los mensajes JSON informativos de la API."""
    stripped = text.lstrip()
    if stripped.startswith("timestamp,"):
        return "csv"
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return "other"
    message = " ".join(str(v) for v in payload.values()).lower()
    if "premium endpoint" in message:
        return "premium_endpoint"
    if any(k in message for k in ("requests per day", "per second", "rate limit", "call frequency")):
        return "rate_limit"
    return "other"


def parse_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV de Alpha Vantage sin columnas {missing}")
    if df.empty:
        raise ValueError("CSV de Alpha Vantage sin filas")
    df = df[CSV_COLUMNS].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def month_range(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def make_http_fetch(api_key: str, interval: str = "30min", timeout: int = 60) -> FetchFn:
    session = requests.Session()

    def fetch(symbol: str, month: str) -> str:
        params = {
            "function": "TIME_SERIES_INTRADAY",
            "symbol": symbol,
            "interval": interval,
            "month": month,
            "outputsize": "full",
            "extended_hours": "false",
            "adjusted": "true",
            "datatype": "csv",
            "apikey": api_key,
        }
        response = session.get(BASE_URL, params=params, timeout=timeout)
        response.raise_for_status()
        return response.text

    return fetch


def download_range(
    symbol: str,
    start: str,
    end: str,
    out_dir: Path,
    fetch: FetchFn,
    sleep_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DownloadReport:
    """Descarga y cachea cada mes que falte. Se detiene ante el primer mensaje no CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = DownloadReport()
    months = month_range(start, end)
    for i, month in enumerate(months):
        target = out_dir / f"{month}.parquet"
        if target.exists():
            report.skipped.append(month)
            continue
        text = fetch(symbol, month)
        kind = classify_response(text)
        if kind != "csv":
            report.stop_reason = kind
            report.pending = [m for m in months[i:] if not (out_dir / f"{m}.parquet").exists()]
            return report
        parse_csv(text).to_parquet(target, index=False)
        report.completed.append(month)
        if sleep_s > 0 and i < len(months) - 1:
            sleep_fn(sleep_s)
    return report


def load_api_key() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Falta ALPHAVANTAGE_API_KEY en el entorno o en .env")
    return key


def main(argv: list[str] | None = None) -> DownloadReport:
    parser = argparse.ArgumentParser(description="Descarga mensual intradiaria de Alpha Vantage")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    fetch = make_http_fetch(load_api_key(), cfg.data.interval)
    report = download_range(cfg.data.symbol, cfg.data.start, cfg.data.end, paths.raw_dir, fetch, cfg.data.request_sleep_s)
    print(f"Meses completados ahora: {len(report.completed)} | ya cacheados: {len(report.skipped)} | pendientes: {len(report.pending)}")
    if report.stop_reason:
        print(f"Detenido por: {report.stop_reason}. Pendientes: {report.pending[:5]}{' ...' if len(report.pending) > 5 else ''}")
    return report


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_alphavantage.py -v`
Expected: 7 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/data/alphavantage.py tests/test_alphavantage.py
git commit -m "feat(data): descarga mensual de Alpha Vantage cacheada, idempotente y con detección de premium/rate limit

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 4: Normalización OHLCV a la rejilla RTH

**Files:**
- Create: `src/data/ohlcv_loader.py`
- Test: `tests/test_ohlcv_loader.py`

**Interfaces:**
- Consumes: `build_rth_grid`, `NY_TZ` (Tarea 2); `data_paths`, `load_config` (Tarea 1).
- Produces: `load_monthly_cache(raw_dir: Path) -> pd.DataFrame`; `detect_bar_label(timestamps: pd.Series) -> str` en `{"start", "end"}`; `normalize_ohlcv(raw: pd.DataFrame, grid: pd.DataFrame, bar_label: str = "auto", bar_minutes: int = 30, max_missing_per_session: int = 3) -> tuple[pd.DataFrame, str]` que devuelve el DataFrame con el esquema de `processed/qqq_30min.parquet` (`ts_close, session_date, bar_in_session, bars_in_session, open, high, low, close, volume, imputed`) y la etiqueta detectada; `build_processed(raw_dir, out_path, start, end, bar_label, bar_minutes) -> pd.DataFrame` que además escribe `<out_path>.meta.json` con `{"bar_label": ...}`; `main(argv=None)`.

- [ ] **Step 1: Escribir el test**

`tests/test_ohlcv_loader.py`:
```python
"""Tests de normalización OHLCV: etiqueta de vela, imputación y descarte fuera de rejilla."""
import numpy as np
import pandas as pd

from src.data.ohlcv_loader import detect_bar_label, normalize_ohlcv


def make_raw(grid: pd.DataFrame, label: str) -> pd.DataFrame:
    ts = grid["ts_close"].dt.tz_localize(None)
    if label == "start":
        ts = ts - pd.Timedelta(minutes=30)
    n = len(grid)
    return pd.DataFrame({
        "timestamp": ts.to_numpy(),
        "open": np.linspace(100, 101, n), "high": np.linspace(101, 102, n),
        "low": np.linspace(99, 100, n), "close": np.linspace(100.5, 101.5, n),
        "volume": np.arange(n) + 1,
    })


def test_detect_bar_label():
    grid = pd.DataFrame({"ts_close": pd.date_range("2021-01-04 10:00", periods=13, freq="30min")})
    assert detect_bar_label(make_raw(grid, "end")["timestamp"]) == "end"
    assert detect_bar_label(make_raw(grid, "start")["timestamp"]) == "start"


def test_start_labeled_input_is_shifted_to_close(grid_2021q1):
    grid = grid_2021q1.head(26)
    out, label = normalize_ohlcv(make_raw(grid, "start"), grid, bar_label="auto")
    assert label == "start"
    assert out["ts_close"].equals(grid["ts_close"])
    assert not out["imputed"].any()
    assert out["close"].iloc[0] == 100.5


def test_missing_bar_is_imputed_with_previous_close(grid_2021q1):
    grid = grid_2021q1.head(26)
    raw = make_raw(grid, "end").drop(index=5).reset_index(drop=True)
    out, _ = normalize_ohlcv(raw, grid, bar_label="end")
    assert len(out) == 26
    assert bool(out["imputed"].iloc[5]) is True
    assert out["close"].iloc[5] == out["close"].iloc[4]
    assert out["open"].iloc[5] == out["close"].iloc[4]
    assert out["volume"].iloc[5] == 0
    assert out["imputed"].sum() == 1


def test_off_grid_rows_are_dropped(grid_2021q1):
    grid = grid_2021q1.head(13)
    raw = make_raw(grid, "end")
    extra = raw.iloc[[0]].copy()
    extra["timestamp"] = pd.Timestamp("2021-01-04 09:00:00")
    raw = pd.concat([extra, raw], ignore_index=True)
    out, _ = normalize_ohlcv(raw, grid, bar_label="end")
    assert len(out) == 13
    assert out["ts_close"].dt.strftime("%H:%M").iloc[0] == "10:00"
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_ohlcv_loader.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.data.ohlcv_loader'`

- [ ] **Step 3: Escribir `src/data/ohlcv_loader.py`**

```python
"""Unión de la caché mensual de Alpha Vantage y normalización a la rejilla RTH.

Salida: `processed/qqq_30min.parquet` con `ts_close` (cierre de vela, tz
America/New_York), OHLCV, `session_date`, `bar_in_session`, `bars_in_session`
e `imputed`. Las velas ausentes se rellenan con el cierre anterior y volumen 0.

Uso: python -m src.data.ohlcv_loader --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.config import data_paths, load_config
from src.data.calendar import NY_TZ, build_rth_grid

log = logging.getLogger(__name__)
PRICE_COLS = ["open", "high", "low", "close"]


def load_monthly_cache(raw_dir: Path) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No hay parquets mensuales en {raw_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def detect_bar_label(timestamps: pd.Series) -> str:
    """'start' si la primera vela típica de la sesión es 09:30; 'end' si es 10:00."""
    ts = pd.to_datetime(timestamps)
    first_per_day = ts.groupby(ts.dt.date).min().dt.strftime("%H:%M")
    mode = first_per_day.mode().iloc[0]
    if mode == "09:30":
        return "start"
    if mode == "10:00":
        return "end"
    raise ValueError(f"No se pudo detectar la etiqueta de vela: primera vela típica a las {mode}")


def normalize_ohlcv(
    raw: pd.DataFrame,
    grid: pd.DataFrame,
    bar_label: str = "auto",
    bar_minutes: int = 30,
    max_missing_per_session: int = 3,
) -> tuple[pd.DataFrame, str]:
    """Alinea el crudo a la rejilla, imputa huecos y descarta velas fuera de rejilla."""
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])  # naive, hora de Nueva York
    label = detect_bar_label(df["timestamp"]) if bar_label == "auto" else bar_label
    if label == "start":
        df["timestamp"] = df["timestamp"] + pd.Timedelta(minutes=bar_minutes)
    df["ts_close"] = df["timestamp"].dt.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="shift_forward")
    df = df.dropna(subset=["ts_close"]).drop(columns=["timestamp"])
    df = df.drop_duplicates("ts_close")

    merged = grid.merge(df[["ts_close", *PRICE_COLS, "volume"]], on="ts_close", how="left")
    merged["imputed"] = merged["close"].isna()
    merged["close"] = merged["close"].ffill()
    for col in ("open", "high", "low"):
        merged[col] = merged[col].fillna(merged["close"])
    merged["volume"] = merged["volume"].fillna(0).astype("int64")
    merged = merged.dropna(subset=["close"]).reset_index(drop=True)  # velas iniciales sin cierre previo

    per_session = merged.groupby("session_date")["imputed"].sum()
    for date, n_missing in per_session[per_session > max_missing_per_session].items():
        log.warning("Sesión %s con %d velas imputadas", date, int(n_missing))
    return merged, label


def build_processed(raw_dir: Path, out_path: Path, start: str, end: str, bar_label: str = "auto", bar_minutes: int = 30) -> pd.DataFrame:
    grid = build_rth_grid(start, end, bar_minutes)
    processed, label = normalize_ohlcv(load_monthly_cache(raw_dir), grid, bar_label, bar_minutes)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(out_path, index=False)
    out_path.with_suffix(".meta.json").write_text(json.dumps({"bar_label": label}), encoding="utf-8")
    log.info("Escrito %s con %d velas (etiqueta de vela: %s)", out_path, len(processed), label)
    return processed


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Normaliza la caché mensual a la rejilla RTH")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    logging.basicConfig(level=logging.INFO)
    return build_processed(paths.raw_dir, paths.processed_ohlcv, cfg.data.start, cfg.data.end, cfg.data.bar_label, cfg.data.bar_minutes)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_ohlcv_loader.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/data/ohlcv_loader.py tests/test_ohlcv_loader.py
git commit -m "feat(data): normalización OHLCV a la rejilla RTH con autodetección de etiqueta e imputación

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 3: Datos semánticos

### Task 5: Constituyentes del Nasdaq-100 y filtrado de FNSPID

**Files:**
- Create: `src/data/nasdaq100.py`
- Create: `src/data/fnspid.py`
- Test: `tests/test_fnspid.py`

**Interfaces:**
- Produces: `NASDAQ100_TICKERS: frozenset[str]`.
- Produces: `parse_fnspid_dates(raw: pd.Series) -> tuple[pd.Series, pd.Series]` (ts_utc tz UTC con NaT en inválidos, time_known int8); `filter_chunk(chunk: pd.DataFrame, tickers: frozenset[str], start_utc: pd.Timestamp, end_utc: pd.Timestamp, max_chars: int) -> pd.DataFrame` con columnas `ts_utc, time_known, symbol, publisher, url, title, text`; `dedup_key(df: pd.DataFrame) -> pd.Series`; `build_news_parquet(csv_path: Path, out_path: Path, tickers, start: str, end: str, chunksize: int = 200_000, max_chars: int = 1000) -> pd.DataFrame` con columnas `article_id (int64 secuencial), ts_utc, time_known, symbols (list[str]), publisher, url, title, text`, ordenado por `ts_utc`; `download_fnspid(repo_id: str, filename: str, dest_dir: Path) -> Path`; `main(argv=None)`.

- [ ] **Step 1: Escribir el test**

`tests/test_fnspid.py`:
```python
"""Tests del filtrado y deduplicación de FNSPID sobre un CSV pequeño."""
import pandas as pd

from src.data.fnspid import build_news_parquet, parse_fnspid_dates
from src.data.nasdaq100 import NASDAQ100_TICKERS

HEADER = "Date,Article_title,Stock_symbol,Url,Publisher,Author,Article,Lsa_summary,Luhn_summary,Textrank_summary,Lexrank_summary\n"
ROWS = [
    # AAPL y MSFT comparten URL -> un solo artículo con dos símbolos
    '2020-06-05 10:30:00 UTC,Apple and Microsoft rally,AAPL,http://x/1,Benzinga,A,body,Summary one.,,,\n',
    '2020-06-05 10:30:00 UTC,Apple and Microsoft rally,MSFT,http://x/1,Benzinga,A,body,Summary one.,,,\n',
    # IBM no está en el NDX -> descartado
    '2020-06-05 11:00:00 UTC,IBM news,IBM,http://x/2,Reuters,A,body,S.,,,\n',
    # fuera del rango de fechas -> descartado
    '2014-01-01 10:00:00 UTC,Old Apple,AAPL,http://x/3,Reuters,A,body,S.,,,\n',
    # solo fecha -> medianoche -> time_known 0
    '2021-03-01,Tesla delivers,TSLA,,Lenta,A,body,Deliveries up.,,,\n',
    # sin URL y mismo título + minuto -> deduplicado por clave alternativa
    '2021-03-02 14:05:10 UTC,Nvidia beats,NVDA,,Lenta,A,body,Beat.,,,\n',
    '2021-03-02 14:05:40 UTC,Nvidia beats,NVDA,,Lenta,A,body,Beat.,,,\n',
]


def test_parse_dates_marks_midnight_as_unknown_time():
    ts, known = parse_fnspid_dates(pd.Series(["2020-06-05 10:30:00 UTC", "2021-03-01", "basura"]))
    assert str(ts.dt.tz) == "UTC"
    assert known.tolist() == [1, 0, 0]
    assert ts.isna().tolist() == [False, False, True]


def test_build_news_parquet_filters_and_dedups(tmp_path):
    csv_path = tmp_path / "news.csv"
    csv_path.write_text(HEADER + "".join(ROWS), encoding="utf-8")
    out = build_news_parquet(csv_path, tmp_path / "news_ndx.parquet", NASDAQ100_TICKERS, "2015-01-01", "2023-12-31", chunksize=3, max_chars=30)
    assert out["article_id"].tolist() == [0, 1, 2]
    assert out["ts_utc"].is_monotonic_increasing
    first = out.iloc[0]
    assert sorted(first["symbols"]) == ["AAPL", "MSFT"]
    assert first["text"] == "Apple and Microsoft rally. Sum"  # truncado a 30 caracteres
    assert first["time_known"] == 1
    assert out.iloc[1]["time_known"] == 0 and out.iloc[1]["symbols"] == ["TSLA"]
    assert out.iloc[2]["symbols"] == ["NVDA"]
    reloaded = pd.read_parquet(tmp_path / "news_ndx.parquet")
    assert len(reloaded) == 3
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fnspid.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.data.fnspid'`

- [ ] **Step 3: Escribir `src/data/nasdaq100.py`**

```python
"""Tickers que pertenecieron al Nasdaq-100 en algún momento entre 2015 y 2023.

Lista estática compilada el 2026-09-13 a partir de los anuncios anuales de
reconstitución del índice (Nasdaq, diciembre de cada año) y de los cambios
intermedios publicados. No se modela la membresía por fecha (Sección 6.1 de la
spec): un ticker que entró en 2021 se admite también en 2016. Incluye
tickers ya retirados (adquisiciones, cambios de nombre) porque FNSPID los
etiqueta con el símbolo vigente en la fecha de la noticia.
"""
from __future__ import annotations

NASDAQ100_TICKERS: frozenset[str] = frozenset({
    # Mega y large caps núcleo
    "AAPL", "MSFT", "AMZN", "NVDA", "META", "FB", "GOOGL", "GOOG", "TSLA", "AVGO", "COST", "NFLX",
    "ADBE", "PEP", "CSCO", "AMD", "TMUS", "CMCSA", "INTC", "INTU", "TXN", "QCOM", "AMGN", "HON",
    "AMAT", "BKNG", "PCLN", "ISRG", "SBUX", "ADP", "MDLZ", "GILD", "VRTX", "ADI", "REGN", "LRCX",
    "PANW", "MU", "PYPL", "SNPS", "CDNS", "KLAC", "MELI", "CSX", "MAR", "ORLY", "ASML", "CTAS",
    "MNST", "NXPI", "ABNB", "PCAR", "FTNT", "CHTR", "WDAY", "ADSK", "ROST", "MRVL", "PAYX", "ODFL",
    "CPRT", "DXCM", "KDP", "AEP", "MRNA", "EXC", "IDXX", "LULU", "KHC", "CTSH", "EA", "VRSK",
    "CSGP", "BIIB", "FAST", "GEHC", "XEL", "ON", "BKR", "CCEP", "ZS", "ANSS", "TTD", "DDOG",
    "TEAM", "ILMN", "WBD", "GFS", "ALGN", "ENPH", "FANG", "DLTR", "WBA", "SIRI", "CDW", "MDB",
    "CRWD", "TTWO", "MCHP", "CEG", "DASH", "SPLK", "ROP", "LIN", "AZN", "ATVI", "EBAY",
    # Miembros retirados o renombrados entre 2015 y 2023
    "JD", "PDD", "BIDU", "NTES", "ZM", "DOCU", "OKTA", "PTON", "SGEN", "MTCH", "CERN", "CHKP",
    "FISV", "FOXA", "FOX", "INCY", "LBTYA", "LBTYK", "CTXS", "XLNX", "MXIM", "SWKS", "TCOM",
    "CTRP", "VOD", "EXPE", "ULTA", "WYNN", "HSIC", "TRIP", "VIAB", "VIAC", "DISH", "JBHT", "QRVO",
    "NCLH", "AAL", "MYL", "WDC", "STX", "SYMC", "NLOK", "ADS", "AKAM", "YHOO", "SNDK", "TSCO",
    "MAT", "HAS", "BMRN", "GRMN", "CA", "ESRX", "XRAY", "VRSN", "NTAP", "LILA", "LILAK", "LVNTA",
    "QVCA", "DISCA", "DISCK", "ALXN", "CELG", "SHPG", "EXPD", "HOLX", "WLTW", "UAL", "SBAC",
    "RIVN", "LCID", "CHRW", "KLAC", "ADS", "BBBY", "SPLK", "CDW", "NXPI", "TMUS", "MDLZ", "CTAS",
})
```

- [ ] **Step 4: Escribir `src/data/fnspid.py`**

```python
"""Descarga y filtrado por chunks del corpus FNSPID (Hugging Face).

El CSV completo (~22 GB) se lee por trozos y se conservan solo las filas de
tickers del Nasdaq-100 dentro del rango de fechas. Se deduplica por URL y,
si no hay URL, por título + minuto. Los símbolos de las filas duplicadas se
agrupan en la lista `symbols`. Las filas con fecha sin hora (00:00:00) se
marcan `time_known = 0`.

Uso: python -m src.data.fnspid --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.nasdaq100 import NASDAQ100_TICKERS

log = logging.getLogger(__name__)
WANTED_COLS = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Lsa_summary"]
OUT_COLS = ["ts_utc", "time_known", "symbol", "publisher", "url", "title", "text"]


def parse_fnspid_dates(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Acepta 'YYYY-MM-DD HH:MM:SS UTC' y 'YYYY-MM-DD'. Medianoche exacta => hora desconocida."""
    cleaned = raw.astype(str).str.strip().str.replace(r"\s*UTC$", "", regex=True)
    ts = pd.to_datetime(cleaned, utc=True, errors="coerce", format="mixed")
    midnight = (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)
    time_known = (ts.notna() & ~midnight).astype("int8")
    return ts, time_known


def _text_column(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name].fillna("").astype(str).str.strip()
    return pd.Series("", index=df.index, dtype=str)


def filter_chunk(chunk: pd.DataFrame, tickers: frozenset[str], start_utc: pd.Timestamp, end_utc: pd.Timestamp, max_chars: int) -> pd.DataFrame:
    df = chunk[chunk["Stock_symbol"].isin(tickers)].copy()
    if df.empty:
        return pd.DataFrame(columns=OUT_COLS)
    ts, known = parse_fnspid_dates(df["Date"])
    df["ts_utc"], df["time_known"] = ts, known
    df = df[df["ts_utc"].notna() & (df["ts_utc"] >= start_utc) & (df["ts_utc"] <= end_utc)].copy()
    title = _text_column(df, "Article_title")
    summary = _text_column(df, "Lsa_summary")
    df["title"] = title
    df["text"] = (title + ". " + summary).str.slice(0, max_chars)
    df["publisher"] = _text_column(df, "Publisher")
    df["url"] = _text_column(df, "Url")
    df["symbol"] = df["Stock_symbol"].astype(str)
    return df[OUT_COLS].reset_index(drop=True)


def dedup_key(df: pd.DataFrame) -> pd.Series:
    """URL si existe; si no, título + timestamp al minuto."""
    alt = df["title"] + "|" + df["ts_utc"].dt.floor("min").astype(str)
    return df["url"].where(df["url"].str.len() > 0, alt)


def build_news_parquet(
    csv_path: Path,
    out_path: Path,
    tickers: frozenset[str],
    start: str,
    end: str,
    chunksize: int = 200_000,
    max_chars: int = 1000,
) -> pd.DataFrame:
    start_utc = pd.Timestamp(start, tz="UTC")
    end_utc = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    seen: set[str] = set()
    symbols_by_key: dict[str, set[str]] = defaultdict(set)
    parts: list[pd.DataFrame] = []
    reader = pd.read_csv(csv_path, chunksize=chunksize, usecols=lambda c: c in WANTED_COLS, dtype=str)
    for i, chunk in enumerate(reader):
        filtered = filter_chunk(chunk, tickers, start_utc, end_utc, max_chars)
        if filtered.empty:
            continue
        keys = dedup_key(filtered)
        for key, symbol in zip(keys, filtered["symbol"]):
            symbols_by_key[key].add(symbol)
        already = keys.map(seen.__contains__).to_numpy(dtype=bool)
        is_new = ~already & ~keys.duplicated(keep="first").to_numpy()
        new_rows = filtered[is_new].copy()
        new_rows["dedup_key"] = keys[is_new].to_numpy()
        seen.update(new_rows["dedup_key"].tolist())
        parts.append(new_rows.drop(columns=["symbol"]))
        log.info("Chunk %d: %d filas conservadas, %d únicas acumuladas", i, len(filtered), len(seen))
    if not parts:
        raise ValueError("Ningún artículo pasó el filtro de tickers y fechas")
    news = pd.concat(parts, ignore_index=True)
    news["symbols"] = news["dedup_key"].map(lambda k: sorted(symbols_by_key[k]))
    news = news.drop(columns=["dedup_key"]).sort_values("ts_utc", kind="stable").reset_index(drop=True)
    news.insert(0, "article_id", np.arange(len(news), dtype="int64"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(out_path, index=False)
    log.info("Escrito %s con %d artículos únicos", out_path, len(news))
    return news


def download_fnspid(repo_id: str, filename: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=str(dest_dir)))


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Filtra FNSPID a tickers del NDX y escribe news_ndx.parquet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--csv", default=None, help="Ruta a un CSV ya descargado; si falta se descarga de HF")
    parser.add_argument("--dest", default="/content/fnspid", help="Directorio efímero para la descarga")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    csv_path = Path(args.csv) if args.csv else download_fnspid(cfg.news.hf_repo, cfg.news.hf_file, Path(args.dest))
    return build_news_parquet(csv_path, paths.news_ndx, NASDAQ100_TICKERS, cfg.data.start, cfg.data.end, cfg.news.chunksize, cfg.news.max_chars)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fnspid.py -v`
Expected: 2 PASSED

- [ ] **Step 6: Commit**

```bash
git add src/data/nasdaq100.py src/data/fnspid.py tests/test_fnspid.py
git commit -m "feat(data): lista de constituyentes NDX y filtrado por chunks de FNSPID con deduplicación

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 6: Alineación noticia-vela

**Files:**
- Create: `src/data/alignment.py`
- Test: `tests/test_alignment.py`

**Interfaces:**
- Consumes: `build_rth_grid` (Tarea 2); `news_ndx.parquet` (Tarea 5).
- Produces: `align_news(news: pd.DataFrame, grid: pd.DataFrame, bar_minutes: int = 30) -> pd.DataFrame` con columnas `article_id (int64), ts_utc (tz UTC), ts_close (tz NY), segment ("in"|"off"), time_known (int8)`. Descarta artículos posteriores al último cierre de la rejilla. `main(argv=None)` escribe `news_aligned.parquet`.

- [ ] **Step 1: Escribir el test**

`tests/test_alignment.py`:
```python
"""Tests de la regla de alineación: in/off market, fin de semana, medianoche, DST y no fuga."""
import pandas as pd

from src.data.alignment import align_news
from src.data.calendar import build_rth_grid


def make_news(rows):
    df = pd.DataFrame(rows, columns=["article_id", "ts_utc", "time_known"])
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def test_alignment_rules_cover_all_cases():
    grid = build_rth_grid("2021-03-08", "2021-03-19")  # incluye el cambio a horario de verano del 2021-03-14
    news = make_news([
        (0, "2021-03-15 14:12:00", 1),  # lunes EDT (UTC-4): 10:12 ET -> vela 10:30, in
        (1, "2021-03-12 15:12:00", 1),  # viernes EST (UTC-5): 10:12 ET -> vela 10:30, in
        (2, "2021-03-15 21:00:00", 1),  # 17:00 EDT tras el cierre -> primera vela del martes, off
        (3, "2021-03-13 15:00:00", 1),  # sábado -> primera vela del lunes, off
        (4, "2021-03-16 00:00:00", 0),  # solo fecha: 20:00 EDT del 15 -> primera vela del 16, off
        (5, "2021-03-15 12:00:00", 1),  # 08:00 EDT premercado -> primera vela del mismo día, off
        (6, "2021-03-19 21:00:00", 1),  # tras el último cierre de la rejilla -> descartado
    ])
    out = align_news(news, grid)
    assert out["article_id"].tolist() == [0, 1, 2, 3, 4, 5]
    closes = out["ts_close"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    assert closes == [
        "2021-03-15 10:30", "2021-03-12 10:30", "2021-03-16 10:00",
        "2021-03-15 10:00", "2021-03-16 10:00", "2021-03-15 10:00",
    ]
    assert out["segment"].tolist() == ["in", "in", "off", "off", "off", "off"]
    assert out["time_known"].tolist() == [1, 1, 1, 1, 0, 1]
    # invariante de no fuga: el cierre de la vela es posterior a la publicación
    assert (out["ts_utc"] < out["ts_close"]).all()


def test_article_exactly_at_close_goes_to_next_bar():
    grid = build_rth_grid("2021-03-15", "2021-03-15")
    news = make_news([(0, "2021-03-15 14:30:00", 1)])  # 10:30:00 EDT exacto
    out = align_news(news, grid)
    assert out["ts_close"].dt.strftime("%H:%M").iloc[0] == "11:00"
    assert out["segment"].iloc[0] == "in"
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_alignment.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.data.alignment'`

- [ ] **Step 3: Escribir `src/data/alignment.py`**

```python
"""Alineación de artículos a la vela intradiaria exacta (Sección 6.3 de la spec).

Regla única: la vela asignada es la primera con `ts_close > ts_utc`
(`searchsorted` por la derecha). El segmento es `in` si el artículo cae dentro
del intervalo de esa vela, `[ts_close - 30min, ts_close)`, y `off` en cualquier
otro caso: premercado, tras el cierre, fines de semana, festivos y filas con
fecha sin hora (00:00 UTC). Como la vela es estrictamente posterior a la
publicación, ningún artículo aporta información futura a su vela.

Uso: python -m src.data.alignment --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.config import data_paths, load_config
from src.data.calendar import build_rth_grid

log = logging.getLogger(__name__)


def _to_ns(series: pd.Series) -> np.ndarray:
    """Timestamps tz-aware -> enteros ns desde epoch en UTC (compatible pandas 2 y 3)."""
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def align_news(news: pd.DataFrame, grid: pd.DataFrame, bar_minutes: int = 30) -> pd.DataFrame:
    grid = grid.sort_values("ts_close").reset_index(drop=True)
    closes_ns = _to_ns(grid["ts_close"])
    t_ns = _to_ns(news["ts_utc"])
    pos = np.searchsorted(closes_ns, t_ns, side="right")  # primera vela con ts_close > t
    keep = pos < len(closes_ns)
    pos_kept = pos[keep]
    bar_ns = int(pd.Timedelta(minutes=bar_minutes).value)
    in_market = (closes_ns[pos_kept] - bar_ns) <= t_ns[keep]

    kept = news.loc[keep, ["article_id", "ts_utc", "time_known"]].reset_index(drop=True)
    kept["ts_close"] = grid["ts_close"].iloc[pos_kept].reset_index(drop=True)
    kept["segment"] = np.where(in_market, "in", "off")
    kept["time_known"] = kept["time_known"].astype("int8")
    dropped = int((~keep).sum())
    if dropped:
        log.info("Descartados %d artículos posteriores al último cierre de la rejilla", dropped)
    return kept[["article_id", "ts_utc", "ts_close", "segment", "time_known"]]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Alinea news_ndx.parquet a la rejilla RTH")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    news = pd.read_parquet(paths.news_ndx, columns=["article_id", "ts_utc", "time_known"])
    grid = build_rth_grid(cfg.data.start, cfg.data.end, cfg.data.bar_minutes)
    aligned = align_news(news, grid, cfg.data.bar_minutes)
    aligned.to_parquet(paths.news_aligned, index=False)
    share_in = float((aligned["segment"] == "in").mean())
    log.info("Escrito %s: %d artículos, %.1f%% en horario, %.1f%% con hora conocida",
             paths.news_aligned, len(aligned), 100 * share_in, 100 * aligned["time_known"].mean())
    return aligned


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_alignment.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/data/alignment.py tests/test_alignment.py
git commit -m "feat(data): alineación de artículos a vela intradiaria con segmentos in/off y garantía de no fuga

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 7: Embeddings FinBERT en memmap reanudable

**Files:**
- Create: `src/data/embeddings.py`
- Test: `tests/test_embeddings.py`

**Interfaces:**
- Produces: protocolo `Encoder` con atributo `d_emb: int` y método `encode(texts: list[str]) -> tuple[np.ndarray, np.ndarray]` (cls `(n, d_emb)` float16, probs `(n, 3)` float32 en orden positive, negative, neutral); clase `FinBertEncoder(model_name="ProsusAI/finbert", device=None, max_tokens=128)`; `embed_news(news: pd.DataFrame, out_dir: Path, encoder: Encoder, batch_size: int = 256, block_size: int = 50_000) -> Path` que escribe `out_dir/cls_fp16.npy` (memmap `(N, d_emb)` indexado por posición = `article_id`), `out_dir/probs.parquet` (`article_id, p_pos, p_neg, p_neu`) y `out_dir/progress.json`; `load_embeddings(path: Path) -> np.memmap`; `main(argv=None)`.

- [ ] **Step 1: Escribir el test con un encoder falso**

`tests/test_embeddings.py`:
```python
"""Tests de escritura del memmap y de la reanudación por bloques, con un encoder determinista."""
import numpy as np
import pandas as pd
import pytest

from src.data.embeddings import embed_news, load_embeddings


class FakeEncoder:
    d_emb = 4

    def __init__(self, fail_on_call: int | None = None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def encode(self, texts):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("corte simulado de sesión")
        cls = np.array([[len(t)] * 4 for t in texts], dtype=np.float16)
        probs = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (len(texts), 1))
        return cls, probs


def make_news(n):
    return pd.DataFrame({"article_id": np.arange(n), "text": ["x" * (i + 1) for i in range(n)]})


def test_embed_news_writes_memmap_and_probs(tmp_path):
    news = make_news(5)
    path = embed_news(news, tmp_path, FakeEncoder(), batch_size=2, block_size=3)
    emb = load_embeddings(path)
    assert emb.shape == (5, 4) and emb.dtype == np.float16
    assert emb[3, 0] == 4.0
    probs = pd.read_parquet(tmp_path / "probs.parquet")
    assert probs["article_id"].tolist() == [0, 1, 2, 3, 4]
    assert np.allclose(probs[["p_pos", "p_neg", "p_neu"]].to_numpy()[0], [0.5, 0.3, 0.2])


def test_embed_news_resumes_from_last_completed_block(tmp_path):
    news = make_news(6)
    # batch_size=1, block_size=2: el bloque 0 usa las llamadas 1 y 2; la llamada 3 falla en el bloque 1
    with pytest.raises(RuntimeError):
        embed_news(news, tmp_path, FakeEncoder(fail_on_call=3), batch_size=1, block_size=2)
    second = FakeEncoder()
    embed_news(news, tmp_path, second, batch_size=1, block_size=2)
    assert second.calls == 4  # solo los artículos 2..5
    emb = load_embeddings(tmp_path / "cls_fp16.npy")
    assert emb[0, 0] == 1.0 and emb[5, 0] == 6.0
    probs = pd.read_parquet(tmp_path / "probs.parquet")
    assert len(probs) == 6
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_embeddings.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.data.embeddings'`

- [ ] **Step 3: Escribir `src/data/embeddings.py`**

```python
"""Embeddings FinBERT congelados (Sección 6.4 de la spec).

Para cada artículo se guarda el estado oculto `[CLS]` de la última capa
(768 dims) en un memmap fp16 indexado por `article_id`, y el softmax de los
logits de sentimiento en orden (positive, negative, neutral). La escritura es
por bloques de `block_size` artículos con un `progress.json`, de modo que una
sesión de Colab cortada se reanuda desde el último bloque completo.

Uso: python -m src.data.embeddings --config configs/colab.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.config import data_paths, load_config

log = logging.getLogger(__name__)


class Encoder(Protocol):
    d_emb: int

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]: ...


class FinBertEncoder:
    """Envuelve ProsusAI/finbert. fp16 en GPU, fp32 en CPU."""

    LABELS = ("positive", "negative", "neutral")

    def __init__(self, model_name: str = "ProsusAI/finbert", device: str | None = None, max_tokens: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # transformers < 4.56 usa torch_dtype
            model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        label2id = {v: k for k, v in id2label.items()}
        self.label_order = [label2id[name] for name in self.LABELS]
        self.d_emb = int(self.model.config.hidden_size)

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
            out = self.model(**enc, output_hidden_states=True)
            cls = out.hidden_states[-1][:, 0].float().cpu().numpy().astype(np.float16)
            probs = torch.softmax(out.logits.float(), dim=-1)[:, self.label_order].cpu().numpy().astype(np.float32)
        return cls, probs


def load_embeddings(path: Path) -> np.memmap:
    return np.load(path, mmap_mode="r")


def embed_news(news: pd.DataFrame, out_dir: Path, encoder: Encoder, batch_size: int = 256, block_size: int = 50_000) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_path = out_dir / "cls_fp16.npy"
    probs_dir = out_dir / "probs_blocks"
    progress_path = out_dir / "progress.json"
    n, d = len(news), int(encoder.d_emb)

    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {"next": 0, "n": n}
    if progress["n"] != n:
        raise ValueError("El número de artículos cambió respecto al progreso guardado; borra el directorio de embeddings para reiniciar")
    mode = "r+" if cls_path.exists() else "w+"
    cls_mm = np.lib.format.open_memmap(cls_path, mode=mode, dtype=np.float16, shape=(n, d))
    probs_dir.mkdir(exist_ok=True)

    texts = news["text"].fillna("").astype(str).tolist()
    ids = news["article_id"].to_numpy()
    for block_start in range(int(progress["next"]), n, block_size):
        block_end = min(block_start + block_size, n)
        probs_rows = []
        for i in range(block_start, block_end, batch_size):
            j = min(i + batch_size, block_end)
            cls, probs = encoder.encode(texts[i:j])
            cls_mm[i:j] = cls
            probs_rows.append(probs)
        cls_mm.flush()
        block_probs = np.concatenate(probs_rows)
        pd.DataFrame({
            "article_id": ids[block_start:block_end],
            "p_pos": block_probs[:, 0], "p_neg": block_probs[:, 1], "p_neu": block_probs[:, 2],
        }).to_parquet(probs_dir / f"block_{block_start:09d}.parquet", index=False)
        progress = {"next": block_end, "n": n}
        progress_path.write_text(json.dumps(progress), encoding="utf-8")
        log.info("Bloque %d-%d completado (%.1f%%)", block_start, block_end, 100 * block_end / n)

    blocks = sorted(probs_dir.glob("block_*.parquet"))
    probs = pd.concat([pd.read_parquet(b) for b in blocks], ignore_index=True).sort_values("article_id").reset_index(drop=True)
    probs.to_parquet(out_dir / "probs.parquet", index=False)
    del cls_mm
    return cls_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Calcula embeddings FinBERT de news_ndx.parquet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    news = pd.read_parquet(paths.news_ndx, columns=["article_id", "text"])
    encoder = FinBertEncoder(cfg.news.finbert_model, max_tokens=cfg.news.max_tokens)
    return embed_news(news, paths.emb_dir, encoder, cfg.news.embed_batch_size, cfg.news.block_size)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_embeddings.py -v`
Expected: 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/data/embeddings.py tests/test_embeddings.py
git commit -m "feat(data): embeddings FinBERT [CLS] fp16 en memmap con probabilidades y reanudación por bloques

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 4: Features, targets, validación y dataset

### Task 8: Diferenciación fraccional FFD y búsqueda de d

**Files:**
- Create: `src/features/fracdiff.py`
- Test: `tests/test_fracdiff.py`

**Interfaces:**
- Produces: `ffd_weights(d: float, tau: float = 1e-4, max_len: int = 10_000) -> np.ndarray` (orden natural, `w[0] = 1`); `frac_diff_ffd(x, d: float, tau: float = 1e-4) -> np.ndarray` con NaN en las primeras `len(w) - 1` posiciones; `adf_pvalue(x) -> float`; `search_min_d(x, d_step: float = 0.05, tau: float = 1e-4, pvalue_threshold: float = 0.05) -> FFDSearchResult` con campos `d, pvalue, corr` y `table: pd.DataFrame[d, pvalue, corr]`.

- [ ] **Step 1: Escribir el test**

`tests/test_fracdiff.py`:
```python
"""Tests de FFD: identidad, primera diferencia, pesos y búsqueda de d."""
import numpy as np

from src.features.fracdiff import adf_pvalue, ffd_weights, frac_diff_ffd, search_min_d


def test_d_zero_is_identity():
    x = np.arange(10, dtype=float)
    np.testing.assert_allclose(frac_diff_ffd(x, 0.0), x)


def test_d_one_is_first_difference():
    x = np.array([1.0, 3.0, 6.0, 10.0, 15.0])
    out = frac_diff_ffd(x, 1.0)
    assert np.isnan(out[0])
    np.testing.assert_allclose(out[1:], np.diff(x))


def test_weights_decay_in_absolute_value():
    w = ffd_weights(0.4, tau=1e-4)
    assert w[0] == 1.0
    assert np.all(np.abs(w[2:]) <= np.abs(w[1:-1]))
    assert abs(w[-1]) >= 1e-4 and len(w) > 10


def test_search_returns_min_d_that_is_stationary():
    # semilla fija: paseo aleatorio no estacionario en d=0 pero estacionario para algún d < 1
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 2000))
    result = search_min_d(x, d_step=0.1, tau=1e-3)
    assert result.pvalue < 0.05
    assert 0.0 < result.d < 1.0
    assert result.table.loc[result.table["d"] == 0.0, "pvalue"].iloc[0] > 0.05
    assert 0.0 < result.corr < 1.0
    assert adf_pvalue(np.diff(x)) < 0.01
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fracdiff.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.features.fracdiff'`

- [ ] **Step 3: Escribir `src/features/fracdiff.py`**

```python
"""Diferenciación fraccional con ventana fija (FFD), López de Prado (2018), cap. 5.

Fundamento: el operador (1 - B)^d con B el operador de retardo se expande en
serie binomial con pesos
    w_0 = 1,   w_k = -w_{k-1} * (d - k + 1) / k.
Para d = 1 se obtiene la primera diferencia [1, -1]; para d = 0 la identidad.
Con 0 < d < 1 los pesos decaen como k^{-(1+d)}: la serie diferenciada retiene
memoria de largo plazo (a diferencia del retorno) pero puede ser estacionaria.
El método FFD trunca los pesos cuando |w_k| < tau y aplica la misma ventana a
toda la serie, evitando el sesgo de la ventana expansiva.

La búsqueda de d recorre una rejilla y elige el mínimo d cuyo test ADF rechaza
la raíz unitaria (p < umbral): el menor d preserva la mayor correlación con la
serie original, es decir, la mayor memoria.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def ffd_weights(d: float, tau: float = 1e-4, max_len: int = 10_000) -> np.ndarray:
    weights = [1.0]
    k = 1
    while k < max_len:
        w = -weights[-1] * (d - k + 1) / k
        if abs(w) < tau:
            break
        weights.append(w)
        k += 1
    return np.asarray(weights, dtype=float)


def frac_diff_ffd(x, d: float, tau: float = 1e-4) -> np.ndarray:
    """Aplica (1 - B)^d con ventana fija. NaN en las primeras len(w) - 1 posiciones."""
    x = np.asarray(x, dtype=float)
    w = ffd_weights(d, tau)
    width = len(w)
    out = np.full(len(x), np.nan)
    if width > len(x):
        return out
    windows = np.lib.stride_tricks.sliding_window_view(x, width)  # cada fila: x[i..i+width-1], antiguo primero
    out[width - 1:] = windows @ w[::-1]  # w[0] multiplica al valor más reciente
    return out


def adf_pvalue(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(adfuller(x, regression="c", autolag="AIC")[1])


@dataclass
class FFDSearchResult:
    d: float
    pvalue: float
    corr: float
    table: pd.DataFrame


def search_min_d(x, d_step: float = 0.05, tau: float = 1e-4, pvalue_threshold: float = 0.05) -> FFDSearchResult:
    """Recorre d en [0, 1] y devuelve el mínimo d con ADF p < umbral, más la tabla completa."""
    x = np.asarray(x, dtype=float)
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, d_step), 4)
    rows: list[tuple[float, float, float]] = []
    chosen: tuple[float, float, float] | None = None
    for d in grid:
        y = frac_diff_ffd(x, float(d), tau)
        mask = ~np.isnan(y)
        pvalue = adf_pvalue(y[mask])
        corr = float(np.corrcoef(x[mask], y[mask])[0, 1]) if mask.sum() > 2 else float("nan")
        rows.append((float(d), pvalue, corr))
        if chosen is None and pvalue < pvalue_threshold:
            chosen = (float(d), pvalue, corr)
    table = pd.DataFrame(rows, columns=["d", "pvalue", "corr"])
    if chosen is None:
        chosen = rows[-1]
    return FFDSearchResult(d=chosen[0], pvalue=chosen[1], corr=chosen[2], table=table)
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fracdiff.py -v`
Expected: 4 PASSED. Si `test_search_returns_min_d_that_is_stationary` fallara en la aserción de `d == 0`, la serie simulada resultó estacionaria por azar: cambiar la semilla a 1 y anotar el cambio en el commit.

- [ ] **Step 5: Commit**

```bash
git add src/features/fracdiff.py tests/test_fracdiff.py
git commit -m "feat(features): diferenciación fraccional FFD de López de Prado con búsqueda de d por ADF

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 9: Indicadores técnicos causales

**Files:**
- Create: `src/features/indicators.py`
- Test: `tests/test_indicators.py`

**Interfaces:**
- Consumes: DataFrame con esquema de `processed/qqq_30min.parquet` (Tarea 4 / fixture `synthetic_ohlcv`).
- Produces: `INDICATOR_COLUMNS: list[str]`; `CALENDAR_COLUMNS = ["tod_sin", "tod_cos", "dow_sin", "dow_cos", "bars_to_close"]`; `compute_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame` con el mismo índice y exactamente las columnas `INDICATOR_COLUMNS`.

- [ ] **Step 1: Escribir el test**

`tests/test_indicators.py`:
```python
"""Tests de indicadores: sin mirada al futuro, columnas, gap y calendario."""
import numpy as np
import pandas as pd

from src.features.indicators import CALENDAR_COLUMNS, INDICATOR_COLUMNS, compute_indicators


def test_no_lookahead_row_t_equals_truncated_computation(synthetic_ohlcv):
    full = compute_indicators(synthetic_ohlcv)
    for t in (100, 400, 777):
        partial = compute_indicators(synthetic_ohlcv.iloc[: t + 1])
        pd.testing.assert_series_equal(full.iloc[t], partial.iloc[t], check_names=False)


def test_columns_and_warmup(synthetic_ohlcv):
    out = compute_indicators(synthetic_ohlcv)
    assert list(out.columns) == INDICATOR_COLUMNS
    assert set(CALENDAR_COLUMNS) <= set(INDICATOR_COLUMNS)
    assert not out.iloc[200:].isna().any().any()
    expected_ret = np.log(synthetic_ohlcv["close"]).diff()
    pd.testing.assert_series_equal(out["ret_1"], expected_ret, check_names=False)


def test_overnight_gap_only_on_first_bar(synthetic_ohlcv):
    out = compute_indicators(synthetic_ohlcv)
    later = synthetic_ohlcv["bar_in_session"] > 0
    assert (out.loc[later, "overnight_gap"] == 0.0).all()
    first = (synthetic_ohlcv["bar_in_session"] == 0) & (synthetic_ohlcv.index > 0)
    assert (out.loc[first, "overnight_gap"] != 0.0).any()


def test_calendar_features(synthetic_ohlcv):
    out = compute_indicators(synthetic_ohlcv)
    assert out[["tod_sin", "tod_cos", "dow_sin", "dow_cos"]].abs().max().max() <= 1.0
    regular_first = (synthetic_ohlcv["bar_in_session"] == 0) & (synthetic_ohlcv["bars_in_session"] == 13)
    assert (out.loc[regular_first, "bars_to_close"] == 12).all()
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_indicators.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.features.indicators'`

- [ ] **Step 3: Escribir `src/features/indicators.py`**

```python
"""Indicadores técnicos causales en pandas puro (Sección 7.3 de la spec).

Todo indicador en la vela t usa solo información hasta t inclusive. Las medias
exponenciales usan `adjust=False` (recursión causal); los rolling son causales
por construcción; el VWAP es acumulado dentro de la sesión. `bars_to_close` se
deriva de `bars_in_session`, conocido de antemano por el calendario.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CALENDAR_COLUMNS = ["tod_sin", "tod_cos", "dow_sin", "dow_cos", "bars_to_close"]
INDICATOR_COLUMNS = [
    "ret_1", "ret_2", "ret_4", "ret_13", "rvol_13", "rvol_65", "rsi_14", "macd_diff",
    "bb_pctb_20", "bb_width_20", "atr_14_rel", "ema_13_ratio", "ema_65_ratio", "volume_z_65",
    "hl_range", "vwap_dev", "overnight_gap", *CALENDAR_COLUMNS,
]


def compute_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    df = ohlcv
    close, high, low, open_ = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float), df["open"].astype(float)
    volume = df["volume"].astype(float)
    out = pd.DataFrame(index=df.index)

    log_close = np.log(close)
    ret_1 = log_close.diff()
    out["ret_1"] = ret_1
    out["ret_2"] = log_close.diff(2)
    out["ret_4"] = log_close.diff(4)
    out["ret_13"] = log_close.diff(13)
    out["rvol_13"] = ret_1.rolling(13).std()
    out["rvol_65"] = ret_1.rolling(65).std()

    # RSI de Wilder: medias exponenciales con alpha = 1/14
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi_14"] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss.replace(0.0, np.nan))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_diff"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    out["bb_pctb_20"] = (close - (ma20 - 2.0 * sd20)) / (4.0 * sd20).replace(0.0, np.nan)
    out["bb_width_20"] = 4.0 * sd20 / ma20

    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr_14_rel"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / close

    out["ema_13_ratio"] = close / close.ewm(span=13, adjust=False).mean() - 1.0
    out["ema_65_ratio"] = close / close.ewm(span=65, adjust=False).mean() - 1.0
    out["volume_z_65"] = (volume - volume.rolling(65).mean()) / volume.rolling(65).std().replace(0.0, np.nan)
    out["hl_range"] = (high - low) / close

    typical = (high + low + close) / 3.0
    session = df["session_date"]
    vwap = (typical * volume).groupby(session).cumsum() / volume.groupby(session).cumsum().replace(0.0, np.nan)
    out["vwap_dev"] = close / vwap - 1.0

    first_bar = df["bar_in_session"] == 0
    out["overnight_gap"] = np.log(open_ / prev_close).where(first_bar, 0.0)

    bar = df["bar_in_session"].astype(float)
    bars_total = df["bars_in_session"].astype(float)
    out["tod_sin"] = np.sin(2.0 * np.pi * bar / 13.0)
    out["tod_cos"] = np.cos(2.0 * np.pi * bar / 13.0)
    dow = pd.to_datetime(df["session_date"]).dt.dayofweek.astype(float)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    out["bars_to_close"] = bars_total - 1.0 - bar
    return out[INDICATOR_COLUMNS]
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_indicators.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/features/indicators.py tests/test_indicators.py
git commit -m "feat(features): indicadores técnicos causales en pandas con test estructural de no mirada al futuro

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 10: Features de noticias por vela y targets

**Files:**
- Create: `src/features/news_features.py`
- Create: `src/features/targets.py`
- Test: `tests/test_news_features.py`, `tests/test_targets.py`

**Interfaces:**
- Produces: `NEWS_FEATURE_COLUMNS = ["n_in", "n_off", "sent_mean_in", "sent_mean_off", "known_frac_in", "known_frac_off", "sent_ewm_in", "sent_ewm_off"]`; `compute_news_features(aligned: pd.DataFrame, probs: pd.DataFrame, grid_ts_close: pd.Series, halflife: int = 13) -> pd.DataFrame` con índice `RangeIndex` alineado por posición a la rejilla y exactamente esas columnas.
- Produces: `TARGET_COLUMNS = ["y1", "y65"]`; `compute_targets(close: pd.Series, horizons: tuple[int, int] = (1, 65)) -> pd.DataFrame` con columnas `y{h}`; `TargetScaler` con `fit(y: np.ndarray) -> TargetScaler` (classmethod), `transform(y) -> np.ndarray`, `inverse(y_std) -> np.ndarray`, `save(path)`, `load(path)` (classmethod), atributos `mean, std: np.ndarray` de forma `(n_targets,)`.

- [ ] **Step 1: Escribir los tests**

`tests/test_news_features.py`:
```python
"""Tests de las 8 features escalares de noticias, separadas in/off."""
import pandas as pd

from src.features.news_features import NEWS_FEATURE_COLUMNS, compute_news_features


def test_news_features_separate_in_and_off(grid_2021q1):
    grid = grid_2021q1.head(13)
    ts = grid["ts_close"]
    aligned = pd.DataFrame({
        "article_id": [0, 1, 2],
        "ts_utc": pd.to_datetime(["2021-01-04 09:00", "2021-01-04 15:10", "2021-01-04 15:20"], utc=True),
        "ts_close": [ts.iloc[0], ts.iloc[1], ts.iloc[1]],
        "segment": ["off", "in", "in"],
        "time_known": [1, 1, 0],
    })
    probs = pd.DataFrame({"article_id": [0, 1, 2], "p_pos": [0.5, 0.7, 0.1], "p_neg": [0.2, 0.2, 0.2], "p_neu": [0.3, 0.1, 0.7]})
    out = compute_news_features(aligned, probs, ts, halflife=13)
    assert list(out.columns) == NEWS_FEATURE_COLUMNS
    assert len(out) == 13 and list(out.index) == list(range(13))
    assert out.loc[1, "n_in"] == 2 and out.loc[1, "n_off"] == 0
    assert abs(out.loc[1, "sent_mean_in"] - 0.2) < 1e-9  # media de (0.5, -0.1)
    assert out.loc[1, "known_frac_in"] == 0.5
    assert out.loc[0, "n_off"] == 1 and abs(out.loc[0, "sent_mean_off"] - 0.3) < 1e-9
    assert abs(out.loc[0, "sent_ewm_off"] - 0.3) < 1e-9  # primer valor de la EWM
    assert 0.0 < out.loc[1, "sent_ewm_off"] < 0.3  # decae con vela vacía
    assert (out.loc[2:, "n_in"] == 0).all()
```

`tests/test_targets.py`:
```python
"""Tests de targets logarítmicos y del escalador."""
import numpy as np
import pandas as pd

from src.features.targets import TARGET_COLUMNS, TargetScaler, compute_targets


def test_targets_are_forward_log_returns():
    close = pd.Series(np.array([100.0, 101.0, 99.0, 102.0, 103.0] + [104.0] * 70))
    y = compute_targets(close, horizons=(1, 65))
    assert list(y.columns) == TARGET_COLUMNS
    assert abs(y["y1"].iloc[0] - np.log(101.0 / 100.0)) < 1e-12
    assert abs(y["y65"].iloc[0] - np.log(close.iloc[65] / 100.0)) < 1e-12
    assert y["y1"].isna().sum() == 1 and y["y65"].isna().sum() == 65


def test_target_scaler_roundtrip_and_json(tmp_path):
    y = np.array([[0.1, 1.0], [0.3, 3.0], [np.nan, 5.0], [0.5, 7.0]])
    scaler = TargetScaler.fit(y)
    np.testing.assert_allclose(scaler.mean, [0.3, 4.0])
    z = scaler.transform(y)
    np.testing.assert_allclose(np.nanmean(z, axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(scaler.inverse(z)[0], y[0])
    scaler.save(tmp_path / "s.json")
    loaded = TargetScaler.load(tmp_path / "s.json")
    np.testing.assert_allclose(loaded.std, scaler.std)
```

- [ ] **Step 2: Ejecutar y verificar que fallan**

Run: `.venv/Scripts/python.exe -m pytest tests/test_news_features.py tests/test_targets.py -v`
Expected: FAIL con `ModuleNotFoundError`

- [ ] **Step 3: Escribir `src/features/news_features.py`**

```python
"""Features escalares de noticias por vela y segmento (Sección 7.4 de la spec).

Para cada vela y cada segmento s en {in, off}, con score = p_pos - p_neg:
n_s (conteo), sent_mean_s (media del score, 0 si no hay artículos),
known_frac_s (fracción con hora conocida) y sent_ewm_s (media exponencial de
sent_mean_s con vida media `halflife` velas, causal). Esta es la separación
cuantitativa entre sentimiento en horario operativo y fuera de él en la rama
numérica.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NEWS_FEATURE_COLUMNS = [
    "n_in", "n_off", "sent_mean_in", "sent_mean_off",
    "known_frac_in", "known_frac_off", "sent_ewm_in", "sent_ewm_off",
]


def compute_news_features(aligned: pd.DataFrame, probs: pd.DataFrame, grid_ts_close: pd.Series, halflife: int = 13) -> pd.DataFrame:
    df = aligned.merge(probs[["article_id", "p_pos", "p_neg"]], on="article_id", how="inner")
    df["score"] = df["p_pos"].astype(float) - df["p_neg"].astype(float)
    agg = (
        df.groupby(["ts_close", "segment"])
        .agg(n=("article_id", "size"), sent_mean=("score", "mean"), known_frac=("time_known", "mean"))
        .unstack("segment")
    )
    grid_index = pd.DatetimeIndex(grid_ts_close)
    agg = agg.reindex(grid_index)
    out = pd.DataFrame(index=grid_index)
    for seg in ("in", "off"):
        n = agg[("n", seg)] if ("n", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        sent = agg[("sent_mean", seg)] if ("sent_mean", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        known = agg[("known_frac", seg)] if ("known_frac", seg) in agg.columns else pd.Series(np.nan, index=grid_index)
        out[f"n_{seg}"] = n.fillna(0.0).astype(float)
        out[f"sent_mean_{seg}"] = sent.fillna(0.0).astype(float)
        out[f"known_frac_{seg}"] = known.fillna(0.0).astype(float)
        out[f"sent_ewm_{seg}"] = out[f"sent_mean_{seg}"].ewm(halflife=halflife, adjust=False).mean()
    return out[NEWS_FEATURE_COLUMNS].reset_index(drop=True)
```

- [ ] **Step 4: Escribir `src/features/targets.py`**

```python
"""Targets de retorno logarítmico a 1 y 65 velas y su estandarización por pliegue."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMNS = ["y1", "y65"]


def compute_targets(close: pd.Series, horizons: tuple[int, int] = (1, 65)) -> pd.DataFrame:
    """y_h(t) = ln(C_{t+h} / C_t) sobre el índice posicional de la rejilla. NaN al final."""
    log_close = np.log(close.astype(float))
    out = pd.DataFrame(index=close.index)
    for h in horizons:
        out[f"y{h}"] = log_close.shift(-h) - log_close
    return out


@dataclass
class TargetScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, y: np.ndarray) -> "TargetScaler":
        y = np.asarray(y, dtype=float)
        std = np.nanstd(y, axis=0)
        return cls(mean=np.nanmean(y, axis=0), std=np.where(std > 1e-12, std, 1.0))

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=float) - self.mean) / self.std

    def inverse(self, y_std: np.ndarray) -> np.ndarray:
        return np.asarray(y_std, dtype=float) * self.std + self.mean

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"mean": self.mean.tolist(), "std": self.std.tolist()}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TargetScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(mean=np.asarray(data["mean"], dtype=float), std=np.asarray(data["std"], dtype=float))
```

- [ ] **Step 5: Ejecutar y verificar que pasan**

Run: `.venv/Scripts/python.exe -m pytest tests/test_news_features.py tests/test_targets.py -v`
Expected: 3 PASSED

- [ ] **Step 6: Commit**

```bash
git add src/features/news_features.py src/features/targets.py tests/test_news_features.py tests/test_targets.py
git commit -m "feat(features): features escalares de noticias in/off por vela, targets log a 1 y 65 velas y escalador

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 11: Selección mRMR (variante FCQ)

**Files:**
- Create: `src/features/mrmr.py`
- Test: `tests/test_mrmr.py`

**Interfaces:**
- Produces: `mrmr_select(X: pd.DataFrame, y: np.ndarray, k: int, always_include: Sequence[str] = ()) -> list[str]`. `y` de forma `(n,)` o `(n, n_targets)`; la relevancia es el máximo del estadístico F sobre los targets. Devuelve primero las `always_include` presentes en `X` y después `k` seleccionadas.

- [ ] **Step 1: Escribir el test**

`tests/test_mrmr.py`:
```python
"""Tests de mRMR: selecciona features relevantes e independientes, descarta la copia redundante."""
import numpy as np
import pandas as pd

from src.features.mrmr import mrmr_select


def make_data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    X = pd.DataFrame({
        "x1": x1,
        "x2": x1 + 0.1 * rng.normal(size=n),  # copia ruidosa de x1: redundante y algo menos relevante
        "x3": x3,
        "x4": rng.normal(size=n),
        "x5": rng.normal(size=n),
    })
    y = 2.0 * x1 + 1.5 * x3 + 0.5 * rng.normal(size=n)
    return X, y


def test_selects_relevant_independent_features_and_skips_duplicate():
    X, y = make_data()
    selected = mrmr_select(X, y, k=2)
    assert selected[0] == "x1"
    assert set(selected) == {"x1", "x3"}


def test_always_include_comes_first_and_counts_extra():
    X, y = make_data()
    selected = mrmr_select(X, y, k=2, always_include=["x5", "no_existe"])
    assert selected[0] == "x5" and len(selected) == 3
    assert "x2" not in selected


def test_two_targets_use_max_relevance():
    X, y = make_data()
    y2 = np.stack([y, X["x4"].to_numpy() + 0.1 * np.random.default_rng(1).normal(size=len(y))], axis=1)
    selected = mrmr_select(X, y2, k=3)
    assert {"x1", "x3", "x4"} == set(selected)


def test_handles_nan_rows_and_constant_columns():
    X, y = make_data()
    X["const"] = 1.0
    X.loc[0, "x1"] = np.nan
    selected = mrmr_select(X, y, k=2)
    assert set(selected) == {"x1", "x3"}
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_mrmr.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.features.mrmr'`

- [ ] **Step 3: Escribir `src/features/mrmr.py`**

```python
"""Selección mRMR, variante FCQ (Zhao, Anand y Wang, 2019, Uber).

Relevancia: estadístico F de la regresión univariante de cada feature contra
el target (máximo sobre los targets cuando hay varios). Redundancia: media de
|corr(x_j, x_i)| con las features ya seleccionadas. En cada iteración se
elige la feature que maximiza el cociente relevancia / redundancia. Las
features `always_include` entran primero y cuentan para la redundancia pero
no para `k`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_regression


def mrmr_select(X: pd.DataFrame, y: np.ndarray, k: int, always_include: Sequence[str] = ()) -> list[str]:
    cols = list(X.columns)
    Xv = X.to_numpy(dtype=float)
    Y = np.asarray(y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    mask = ~np.isnan(Xv).any(axis=1) & ~np.isnan(Y).any(axis=1)
    Xv, Y = Xv[mask], Y[mask]

    relevance = np.zeros(len(cols))
    for j in range(Y.shape[1]):
        with np.errstate(divide="ignore", invalid="ignore"):
            f_stat, _ = f_regression(Xv, Y[:, j])
        relevance = np.maximum(relevance, np.nan_to_num(f_stat, nan=0.0, posinf=0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.nan_to_num(np.abs(np.corrcoef(Xv, rowvar=False)), nan=0.0)

    index = {c: i for i, c in enumerate(cols)}
    selected = [c for c in always_include if c in index]
    candidates = [c for c in cols if c not in selected]
    target_len = len(selected) + k
    while candidates and len(selected) < target_len:
        best, best_score = candidates[0], -np.inf
        for c in candidates:
            i = index[c]
            redundancy = float(np.mean([corr[i, index[s]] for s in selected])) if selected else 0.0
            score = relevance[i] / max(redundancy, 1e-6)
            if score > best_score:
                best, best_score = c, score
        selected.append(best)
        candidates.remove(best)
    return selected
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_mrmr.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/features/mrmr.py tests/test_mrmr.py
git commit -m "feat(features): selección mRMR variante FCQ con relevancia F y redundancia por correlación

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 12: Purged walk-forward con embargo

**Files:**
- Create: `src/evaluation/purged_cv.py`
- Test: `tests/test_purged_cv.py`

**Interfaces:**
- Produces: `FoldSplit` (frozen dataclass: `fold: int, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray`, propiedad `train_end: int` = `test_idx[0] - 2*horizon`, guardado como campo `horizon: int`); `purged_walk_forward(n_samples: int, test_start_idx: int, n_folds: int, horizon: int, val_frac: float = 0.1) -> list[FoldSplit]`; `first_index_at_or_after(ts: pd.Series, date: str) -> int`.

- [ ] **Step 1: Escribir el test**

`tests/test_purged_cv.py`:
```python
"""Tests de la validación walk-forward purgada: cronología, purga, embargo y validación interna."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.purged_cv import first_index_at_or_after, purged_walk_forward


def test_five_folds_respect_purge_and_embargo():
    H = 65
    folds = purged_walk_forward(n_samples=10_000, test_start_idx=6_000, n_folds=5, horizon=H, val_frac=0.1)
    assert len(folds) == 5
    assert folds[0].test_idx[0] == 6_000 and folds[-1].test_idx[-1] == 9_999
    for k, f in enumerate(folds):
        assert f.fold == k
        assert len(f.test_idx) == 800
        assert f.train_idx.max() + 2 * H < f.test_idx.min()
        assert f.val_idx.max() + H < f.test_idx.min()
        assert f.train_idx.max() + H < f.val_idx.min()
        assert f.train_end == f.test_idx[0] - 2 * H
        assert set(f.train_idx).isdisjoint(f.val_idx) and set(f.val_idx).isdisjoint(f.test_idx)
        assert 0.09 < len(f.val_idx) / f.train_end < 0.11
    for prev, nxt in zip(folds, folds[1:]):
        assert prev.test_idx[-1] + 1 == nxt.test_idx[0]
        assert len(nxt.train_idx) > len(prev.train_idx)  # ventana expansiva


def test_rejects_too_small_history():
    with pytest.raises(ValueError):
        purged_walk_forward(n_samples=1000, test_start_idx=100, n_folds=5, horizon=65)


def test_first_index_at_or_after():
    ts = pd.Series(pd.date_range("2021-01-04 10:00", periods=40, freq="30min", tz="America/New_York"))
    assert first_index_at_or_after(ts, "2021-01-04") == 0
    assert first_index_at_or_after(ts, "2021-01-04 11:00") == 2
    with pytest.raises(ValueError):
        first_index_at_or_after(ts, "2030-01-01")
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_purged_cv.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.evaluation.purged_cv'`

- [ ] **Step 3: Escribir `src/evaluation/purged_cv.py`**

```python
"""Purged walk-forward con embargo (Sección 8.1 de la spec; López de Prado, cap. 7).

Una muestra en t tiene etiqueta que abarca [t, t + H]. Para que ninguna
etiqueta de entrenamiento toque el bloque de test que empieza en `test_start`:
- purga: se eliminan las muestras con t + H >= test_start;
- embargo: se añade un margen adicional de H velas.
Equivale a train_end = test_start - 2H (exclusivo). La validación interna es
el último `val_frac` de [0, train_end) con purga de H entre entrenamiento y
validación. Los índices son posiciones en la rejilla de velas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldSplit:
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    horizon: int

    @property
    def train_end(self) -> int:
        return int(self.test_idx[0]) - 2 * self.horizon


def purged_walk_forward(n_samples: int, test_start_idx: int, n_folds: int, horizon: int, val_frac: float = 0.1) -> list[FoldSplit]:
    if test_start_idx <= 4 * horizon:
        raise ValueError(f"Historia insuficiente antes del test: {test_start_idx} <= 4H = {4 * horizon}")
    if test_start_idx >= n_samples:
        raise ValueError("test_start_idx debe ser menor que n_samples")
    edges = np.linspace(test_start_idx, n_samples, n_folds + 1).astype(int)
    folds: list[FoldSplit] = []
    for k in range(n_folds):
        test_idx = np.arange(edges[k], edges[k + 1])
        train_end = int(edges[k]) - 2 * horizon
        n_val = int(round(train_end * val_frac))
        val_start = train_end - n_val
        train_idx = np.arange(0, max(val_start - horizon, 0))
        val_idx = np.arange(val_start, train_end)
        folds.append(FoldSplit(fold=k, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, horizon=horizon))
    return folds


def first_index_at_or_after(ts: pd.Series, date: str) -> int:
    """Posición de la primera vela con ts_close >= date (interpretada en la zona horaria de ts)."""
    target = pd.Timestamp(date, tz=str(ts.dt.tz)) if ts.dt.tz is not None else pd.Timestamp(date)
    hits = np.flatnonzero((ts >= target).to_numpy())
    if len(hits) == 0:
        raise ValueError(f"Ninguna vela en o después de {date}")
    return int(hits[0])
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_purged_cv.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/evaluation/purged_cv.py tests/test_purged_cv.py
git commit -m "feat(evaluation): purged walk-forward de 5 pliegues con purga y embargo de H velas

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 13: Índice de artículos, dataset multimodal e inyección sintética

**Files:**
- Create: `src/features/dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `news_aligned` (Tarea 6), memmap de embeddings (Tarea 7).
- Produces: `build_article_index(aligned: pd.DataFrame, grid_ts_close: pd.Series, k_in: int, k_off: int) -> tuple[np.ndarray, np.ndarray]` (`art_idx (N, 2, K_max)` int64 con `-1` de relleno, segmento 0 = in, 1 = out; `art_known (N, 2, K_max)` float32); `compute_candle_mean_cls(art_idx, emb, chunk: int = 2048) -> np.ndarray (N, 2, d)` float32; `valid_positions(features: np.ndarray, y: np.ndarray, lookback: int) -> np.ndarray`; `SyntheticBank` (dataclass: `x_num (Ns, L, F)`, `y (Ns, 2)`, `anchor_pos (Ns,)`); `HybridDataset(x_num, y, positions, art_idx, art_known, emb, lookback, text_window, synthetic=None)` cuyo `__getitem__` devuelve dict con `x_num (L, F) f32`, `text_emb (M, 2, K, d) f16`, `text_mask (M, 2, K) bool`, `text_known (M, 2, K) f32`, `y (2,) f32`, `is_synthetic` bool escalar; `MixedBatchSampler(n_real, n_syn, batch_size, rho, seed)` con `set_epoch(e)`.

- [ ] **Step 1: Escribir el test**

`tests/test_dataset.py`:
```python
"""Tests del índice de artículos, del dataset multimodal y del sampler con inyección."""
import numpy as np
import pandas as pd
import torch

from src.features.dataset import (
    HybridDataset, MixedBatchSampler, SyntheticBank, build_article_index, compute_candle_mean_cls, valid_positions,
)


def make_aligned(ts):
    return pd.DataFrame({
        "article_id": [0, 1, 2, 3, 4],
        "ts_utc": pd.to_datetime(["2021-01-04 12:00", "2021-01-04 12:30", "2021-01-04 13:00", "2021-01-05 15:10", "2021-01-05 15:20"], utc=True),
        "ts_close": [ts.iloc[0], ts.iloc[0], ts.iloc[0], ts.iloc[14], ts.iloc[14]],
        "segment": ["off", "off", "off", "in", "in"],
        "time_known": [1, 0, 1, 1, 1],
    })


def test_build_article_index_keeps_most_recent(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    art_idx, art_known = build_article_index(make_aligned(ts), ts, k_in=1, k_off=2)
    assert art_idx.shape == (60, 2, 2) and art_known.shape == (60, 2, 2)
    assert art_idx[0, 1].tolist() == [1, 2]  # los dos más recientes de tres artículos off
    assert art_known[0, 1].tolist() == [0.0, 1.0]
    assert art_idx[14, 0].tolist() == [4, -1]  # k_in = 1: solo el más reciente
    assert (art_idx[1:14] == -1).all()


def test_candle_mean_cls_and_valid_positions():
    emb = np.arange(5 * 3, dtype=np.float16).reshape(5, 3)
    art_idx = np.full((2, 2, 2), -1, dtype=np.int64)
    art_idx[0, 1] = [1, 2]
    mean = compute_candle_mean_cls(art_idx, emb)
    np.testing.assert_allclose(mean[0, 1], (emb[1].astype(float) + emb[2].astype(float)) / 2)
    assert (mean[1] == 0).all()
    X = np.ones((10, 2)); X[:3] = np.nan
    y = np.ones((10, 2)); y[-2:] = np.nan
    assert valid_positions(X, y, lookback=3).tolist() == [5, 6, 7]


def test_dataset_items_and_synthetic_injection(grid_2021q1):
    ts = grid_2021q1["ts_close"].head(60)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(5, 6)).astype(np.float16)
    art_idx, art_known = build_article_index(make_aligned(ts), ts, k_in=1, k_off=2)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = rng.normal(size=(60, 2)).astype(np.float32)
    positions = np.array([14, 20, 30])
    ds = HybridDataset(x, y, positions, art_idx, art_known, emb, lookback=10, text_window=4)
    item = ds[0]
    assert item["x_num"].shape == (10, 3) and item["text_emb"].shape == (4, 2, 2, 6)
    assert item["text_emb"].dtype == torch.float16 and item["text_mask"].dtype == torch.bool
    torch.testing.assert_close(item["x_num"], torch.from_numpy(x[5:15]))
    assert item["text_mask"][3, 0].tolist() == [True, False]  # vela 14, segmento in, 1 artículo
    torch.testing.assert_close(item["text_emb"][3, 0, 0].float(), torch.from_numpy(emb[4].astype(np.float32)))
    assert (item["text_emb"][3, 0, 1] == 0).all()
    assert bool(item["is_synthetic"]) is False

    bank = SyntheticBank(x_num=np.zeros((2, 10, 3), np.float32), y=np.ones((2, 2), np.float32), anchor_pos=np.array([14, 20]))
    ds_syn = HybridDataset(x, y, positions, art_idx, art_known, emb, lookback=10, text_window=4, synthetic=bank)
    assert len(ds_syn) == 5
    syn_item = ds_syn[3]
    assert bool(syn_item["is_synthetic"]) is True and (syn_item["x_num"] == 0).all()
    assert syn_item["text_mask"][3, 0].tolist() == [True, False]  # texto heredado del ancla 14


def test_mixed_batch_sampler_mixes_fixed_ratio():
    sampler = MixedBatchSampler(n_real=100, n_syn=20, batch_size=10, rho=0.2, seed=0)
    batches = list(iter(sampler))
    assert len(batches) == len(sampler) == 13
    reals = [i for b in batches for i in b if i < 100]
    assert sorted(reals) == list(range(100))
    for b in batches[:-1]:
        assert sum(i >= 100 for i in b) == 2 and len(b) == 10
    sampler.set_epoch(1)
    assert list(iter(sampler))[0] != batches[0]
    pure = MixedBatchSampler(n_real=25, n_syn=0, batch_size=10, rho=0.2, seed=0)
    assert [len(b) for b in pure] == [10, 10, 5]
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dataset.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.features.dataset'`

- [ ] **Step 3: Escribir `src/features/dataset.py`**

```python
"""Dataset multimodal de ventanas (Sección 8.2 de la spec) e inyección sintética (10.4).

Cada muestra t contiene la ventana numérica [t-L+1, t] y, para las últimas M
velas, hasta K artículos por segmento (in/off) leídos del memmap de
embeddings. Las muestras sintéticas del GAN heredan los tensores de texto de
su ventana ancla. `MixedBatchSampler` sustituye una fracción rho de cada lote
por muestras sintéticas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler


def _to_ns(series: pd.Series) -> np.ndarray:
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def build_article_index(aligned: pd.DataFrame, grid_ts_close: pd.Series, k_in: int, k_off: int) -> tuple[np.ndarray, np.ndarray]:
    """Para cada vela y segmento, los K artículos más recientes (por ts_utc). -1 = relleno."""
    k_max = max(k_in, k_off)
    n = len(grid_ts_close)
    art_idx = np.full((n, 2, k_max), -1, dtype=np.int64)
    art_known = np.zeros((n, 2, k_max), dtype=np.float32)
    lookup = pd.Series(np.arange(n), index=_to_ns(grid_ts_close))
    df = aligned.sort_values("ts_utc", kind="stable")
    bar_pos = lookup.reindex(_to_ns(df["ts_close"])).to_numpy()
    df = df.assign(bar_pos=bar_pos).dropna(subset=["bar_pos"])
    df = df.assign(bar_pos=df["bar_pos"].astype(int), seg_i=(df["segment"] == "off").astype(int))
    for (pos, seg), group in df.groupby(["bar_pos", "seg_i"], sort=False):
        k = k_off if seg == 1 else k_in
        ids = group["article_id"].to_numpy()[-k:]
        known = group["time_known"].to_numpy()[-k:].astype(np.float32)
        art_idx[pos, seg, : len(ids)] = ids
        art_known[pos, seg, : len(ids)] = known
    return art_idx, art_known


def compute_candle_mean_cls(art_idx: np.ndarray, emb: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Media de los [CLS] por vela y segmento, (N, 2, d) float32; ceros si el bucket está vacío."""
    n, _, _ = art_idx.shape
    d = emb.shape[1]
    out = np.zeros((n, 2, d), dtype=np.float32)
    for start in range(0, n, chunk):
        idx = art_idx[start : start + chunk]
        mask = idx >= 0
        flat = np.where(mask, idx, 0).reshape(-1)
        vec = np.asarray(emb[flat], dtype=np.float32).reshape(idx.shape + (d,))
        vec[~mask] = 0.0
        count = mask.sum(axis=-1, keepdims=True).astype(np.float32)
        out[start : start + chunk] = vec.sum(axis=-2) / np.maximum(count, 1.0)
    return out


def valid_positions(features: np.ndarray, y: np.ndarray, lookback: int) -> np.ndarray:
    """Posiciones t con ventana [t-L+1, t] sin NaN en features y targets no NaN."""
    row_ok = ~np.isnan(features).any(axis=1)
    window_ok = pd.Series(row_ok.astype(float)).rolling(lookback).min().to_numpy() == 1.0
    y_ok = ~np.isnan(y).any(axis=1)
    return np.flatnonzero(window_ok & y_ok)


@dataclass
class SyntheticBank:
    x_num: np.ndarray  # (Ns, L, F) float32, ya escalado
    y: np.ndarray  # (Ns, 2) float32, estandarizado
    anchor_pos: np.ndarray  # (Ns,) posición de la ventana ancla real


class HybridDataset(Dataset):
    def __init__(self, x_num, y, positions, art_idx, art_known, emb, lookback: int, text_window: int, synthetic: SyntheticBank | None = None):
        if text_window > lookback:
            raise ValueError("text_window no puede superar lookback")
        self.x_num = np.asarray(x_num, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.positions = np.asarray(positions, dtype=np.int64)
        self.art_idx, self.art_known, self.emb = art_idx, art_known, emb
        self.lookback, self.text_window = lookback, text_window
        self.synthetic = synthetic
        self.n_real = len(self.positions)
        self.n_syn = 0 if synthetic is None else len(synthetic.y)
        self.d_emb = emb.shape[1]
        self.k_max = art_idx.shape[2]

    def __len__(self) -> int:
        return self.n_real + self.n_syn

    def _text(self, t: int):
        sl = slice(t - self.text_window + 1, t + 1)
        idx = self.art_idx[sl]
        known = self.art_known[sl]
        mask = idx >= 0
        flat = np.where(mask, idx, 0).reshape(-1)
        vec = np.asarray(self.emb[flat], dtype=np.float16).reshape(self.text_window, 2, self.k_max, self.d_emb)
        vec[~mask] = 0
        return torch.from_numpy(vec), torch.from_numpy(mask.copy()), torch.from_numpy(known.astype(np.float32))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if i < self.n_real:
            t = int(self.positions[i])
            x = self.x_num[t - self.lookback + 1 : t + 1]
            y = self.y[t]
            is_syn = False
        else:
            j = i - self.n_real
            x = self.synthetic.x_num[j]
            y = self.synthetic.y[j]
            t = int(self.synthetic.anchor_pos[j])
            is_syn = True
        emb, mask, known = self._text(t)
        return {
            "x_num": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            "text_emb": emb,
            "text_mask": mask,
            "text_known": known,
            "y": torch.from_numpy(np.asarray(y, dtype=np.float32)),
            "is_synthetic": torch.tensor(is_syn),
        }


class MixedBatchSampler(Sampler[list[int]]):
    """Cada lote lleva round(rho * B) índices sintéticos (>= n_real) y el resto reales sin repetición."""

    def __init__(self, n_real: int, n_syn: int, batch_size: int, rho: float, seed: int = 0):
        self.n_real, self.n_syn, self.batch_size, self.seed = n_real, n_syn, batch_size, seed
        self.n_syn_per_batch = int(round(rho * batch_size)) if n_syn > 0 else 0
        self.n_real_per_batch = max(batch_size - self.n_syn_per_batch, 1)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return math.ceil(self.n_real / self.n_real_per_batch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        real = rng.permutation(self.n_real)
        for start in range(0, self.n_real, self.n_real_per_batch):
            batch = real[start : start + self.n_real_per_batch].tolist()
            if self.n_syn_per_batch:
                syn = rng.choice(self.n_syn, self.n_syn_per_batch, replace=self.n_syn < self.n_syn_per_batch)
                batch += (self.n_real + syn).tolist()
            yield batch
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dataset.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Ejecutar la suite completa y commit**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: todo PASSED

```bash
git add src/features/dataset.py tests/test_dataset.py
git commit -m "feat(features): índice de artículos por vela, dataset multimodal y sampler con inyección sintética

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 5: Modelos

### Task 14: Bloques base GLU, GRN y GateAddNorm

**Files:**
- Create: `src/models/layers.py`
- Test: `tests/test_layers.py`

**Interfaces:**
- Produces: `GatedLinearUnit(d_in, d_out, dropout=0.0)`; `GatedResidualNetwork(d_in, d_hidden, d_out, dropout=0.0, d_context=None)` con `forward(x, context=None)`; `GateAddNorm(d, dropout=0.0)` con `forward(x, skip)`.

- [ ] **Step 1: Escribir el test**

`tests/test_layers.py`:
```python
"""Tests de formas y comportamiento de GLU, GRN y GateAddNorm."""
import torch

from src.models.layers import GateAddNorm, GatedLinearUnit, GatedResidualNetwork


def test_glu_shape():
    glu = GatedLinearUnit(6, 4)
    assert glu(torch.randn(2, 5, 6)).shape == (2, 5, 4)


def test_grn_projects_and_uses_context():
    torch.manual_seed(0)
    grn = GatedResidualNetwork(6, 8, 4, d_context=3)
    x = torch.randn(2, 5, 6)
    c = torch.randn(2, 5, 3)
    out = grn(x, c)
    assert out.shape == (2, 5, 4)
    assert not torch.allclose(out, grn(x, torch.zeros_like(c)))
    same_dim = GatedResidualNetwork(4, 4, 4)
    assert isinstance(same_dim.skip, torch.nn.Identity)


def test_gate_add_norm_shape_and_gradient():
    gan = GateAddNorm(4)
    x = torch.randn(3, 4, requires_grad=True)
    out = gan(x, torch.randn(3, 4))
    assert out.shape == (3, 4)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_layers.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.models.layers'`

- [ ] **Step 3: Escribir `src/models/layers.py`**

```python
"""Bloques base del Temporal Fusion Transformer (Lim et al., 2021).

GLU(x) = (W_a x + b_a) ⊙ σ(W_b x + b_b): compuerta lineal que permite al
modelo anular un bloque entero cuando no aporta.

GRN(x, c) = LayerNorm(skip(x) + GLU(W_2 ELU(W_1 x + W_3 c + b_1) + b_2)):
red residual con compuerta; es la unidad no lineal de todo el TFT. El
contexto c es opcional (aquí no hay covariables estáticas, Sección 9.1).

GateAddNorm(x, skip) = LayerNorm(skip + GLU(x)): salto con compuerta.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GatedLinearUnit(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(self.dropout(x)).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.0, d_context: int | None = None):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc_context = nn.Linear(d_context, d_hidden, bias=False) if d_context else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.glu = GatedLinearUnit(d_hidden, d_out, dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        h = self.fc1(x)
        if context is not None and self.fc_context is not None:
            h = h + self.fc_context(context)
        h = self.fc2(F.elu(h))
        return self.norm(self.skip(x) + self.glu(h))


class GateAddNorm(nn.Module):
    def __init__(self, d: int, dropout: float = 0.0):
        super().__init__()
        self.glu = GatedLinearUnit(d, d, dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.norm(skip + self.glu(x))
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_layers.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/models/layers.py tests/test_layers.py
git commit -m "feat(models): bloques GLU, GRN y GateAddNorm del TFT

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 15: Encoder TFT con VSN y atención interpretable

**Files:**
- Create: `src/models/tft.py`
- Test: `tests/test_tft.py`

**Interfaces:**
- Consumes: `GatedResidualNetwork`, `GateAddNorm` (Tarea 14).
- Produces: `VariableSelectionNetwork(n_vars, d_model, dropout)` con `forward(x: (B, L, n_vars)) -> (out (B, L, d), weights (B, L, n_vars))`; `InterpretableMultiHeadAttention(d_model, n_heads, dropout)` con `forward(x, mask) -> (out, attn (B, n_heads, L, L))`; `TFTEncoder(n_vars, d_model, n_heads, dropout)` con `forward(x_num) -> (H (B, L, d), vsn_weights (B, L, n_vars))`.

- [ ] **Step 1: Escribir el test**

`tests/test_tft.py`:
```python
"""Tests del encoder TFT: formas, pesos VSN normalizados y causalidad."""
import torch

from src.models.tft import InterpretableMultiHeadAttention, TFTEncoder, VariableSelectionNetwork


def test_vsn_weights_sum_to_one():
    torch.manual_seed(0)
    vsn = VariableSelectionNetwork(n_vars=5, d_model=8, dropout=0.0)
    out, w = vsn(torch.randn(2, 7, 5))
    assert out.shape == (2, 7, 8) and w.shape == (2, 7, 5)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 7))


def test_attention_is_causal_with_mask():
    torch.manual_seed(0)
    attn = InterpretableMultiHeadAttention(d_model=8, n_heads=2, dropout=0.0)
    L = 6
    mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    out, a = attn(torch.randn(1, L, 8), mask)
    assert out.shape == (1, L, 8) and a.shape == (1, 2, L, L)
    assert torch.all(a[..., 0, 1:] == 0)  # el primer paso solo se atiende a sí mismo


def test_encoder_is_causal_and_returns_weights():
    torch.manual_seed(0)
    enc = TFTEncoder(n_vars=4, d_model=8, n_heads=2, dropout=0.0).eval()
    x = torch.randn(3, 10, 4)
    H, w = enc(x)
    assert H.shape == (3, 10, 8) and w.shape == (3, 10, 4)
    x2 = x.clone()
    x2[:, 7:, :] += 5.0  # perturbar el futuro relativo a t = 6
    H2, _ = enc(x2)
    torch.testing.assert_close(H[:, :7], H2[:, :7])
    assert not torch.allclose(H[:, 7:], H2[:, 7:])
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tft.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.models.tft'`

- [ ] **Step 3: Escribir `src/models/tft.py`**

```python
"""Encoder Temporal Fusion Transformer reducido (Sección 9.1 de la spec).

1. Embedding lineal por variable: cada feature escalar -> R^d.
2. Red de Selección de Variables (VSN): una GRN por variable y otra GRN sobre
   la concatenación aplanada que produce pesos softmax v_t por vela; la salida
   es sum_j v_{t,j} GRN_j(e_{t,j}). Los pesos permiten leer qué indicadores el
   modelo suprime en cada régimen.
3. LSTM causal con GateAddNorm respecto a la entrada.
4. Atención multicabeza interpretable: Q y K por cabeza, V compartido entre
   cabezas y media de cabezas, con máscara causal, de modo que la matriz de
   atención media es directamente interpretable.
5. GRN posición a posición y GateAddNorm final contra la salida del LSTM.
Sin covariables estáticas: un solo activo.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.models.layers import GateAddNorm, GatedResidualNetwork


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_vars: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.n_vars, self.d_model = n_vars, d_model
        self.emb_weight = nn.Parameter(torch.randn(n_vars, d_model) * 0.1)
        self.emb_bias = nn.Parameter(torch.zeros(n_vars, d_model))
        self.var_grns = nn.ModuleList([GatedResidualNetwork(d_model, d_model, d_model, dropout) for _ in range(n_vars)])
        self.weight_grn = GatedResidualNetwork(n_vars * d_model, d_model, n_vars, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = x.unsqueeze(-1) * self.emb_weight + self.emb_bias  # (B, L, n_vars, d)
        flat = embedded.flatten(start_dim=-2)  # (B, L, n_vars * d)
        weights = torch.softmax(self.weight_grn(flat), dim=-1)  # (B, L, n_vars)
        processed = torch.stack([grn(embedded[..., j, :]) for j, grn in enumerate(self.var_grns)], dim=-2)
        out = (weights.unsqueeze(-1) * processed).sum(dim=-2)
        return out, weights


class InterpretableMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.q_proj = nn.ModuleList([nn.Linear(d_model, self.d_k) for _ in range(n_heads)])
        self.k_proj = nn.ModuleList([nn.Linear(d_model, self.d_k) for _ in range(n_heads)])
        self.v_proj = nn.Linear(d_model, self.d_k)  # valor compartido entre cabezas
        self.out = nn.Linear(self.d_k, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.v_proj(x)
        heads, attns = [], []
        for h in range(self.n_heads):
            scores = self.q_proj[h](x) @ self.k_proj[h](x).transpose(-1, -2) / math.sqrt(self.d_k)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = self.dropout(torch.softmax(scores, dim=-1))
            heads.append(attn @ v)
            attns.append(attn)
        out = self.out(torch.stack(heads, dim=0).mean(dim=0))
        return out, torch.stack(attns, dim=1)


class TFTEncoder(nn.Module):
    def __init__(self, n_vars: int, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.vsn = VariableSelectionNetwork(n_vars, d_model, dropout)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.gate_lstm = GateAddNorm(d_model, dropout)
        self.attention = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        self.gate_attention = GateAddNorm(d_model, dropout)
        self.positionwise = GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.gate_out = GateAddNorm(d_model, dropout)

    def forward(self, x_num: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        selected, vsn_weights = self.vsn(x_num)
        lstm_out, _ = self.lstm(selected)
        h = self.gate_lstm(lstm_out, selected)
        L = x_num.size(1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x_num.device), diagonal=1)
        attended, _ = self.attention(h, causal)
        h2 = self.gate_attention(attended, h)
        h3 = self.positionwise(h2)
        return self.gate_out(h3, h), vsn_weights
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_tft.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/models/tft.py tests/test_tft.py
git commit -m "feat(models): encoder TFT con VSN, LSTM causal y atención multicabeza interpretable

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 16: Rama semántica con agregación por atención

**Files:**
- Create: `src/models/text_branch.py`
- Test: `tests/test_text_branch.py`

**Interfaces:**
- Produces: `ArticleAttentionPooling(d_emb=768, d_att=128)` con `forward(emb (B, M, 2, K, d_emb), mask (B, M, 2, K) bool, known (B, M, 2, K)) -> (E (B, M, 2, d_emb), alpha (B, M, 2, K))`; `TextBranch(d_emb, d_model, text_window, d_att)` con `forward(emb, mask, known) -> (T (B, 2M, d_model), alpha)`. El orden de tokens en T es `[(m=0, in), (m=0, off), (m=1, in), ...]`.

- [ ] **Step 1: Escribir el test**

`tests/test_text_branch.py`:
```python
"""Tests de la agregación por atención: normalización, buckets vacíos, flag de hora y formas."""
import torch

from src.models.text_branch import ArticleAttentionPooling, TextBranch


def make_inputs(B=2, M=3, K=4, d=16, seed=0):
    torch.manual_seed(seed)
    emb = torch.randn(B, M, 2, K, d).half()
    mask = torch.zeros(B, M, 2, K, dtype=torch.bool)
    mask[:, :, 0, :2] = True  # segmento in: 2 artículos válidos; segmento off: vacío
    known = torch.ones(B, M, 2, K)
    return emb, mask, known


def test_alpha_is_normalized_on_valid_and_zero_on_masked():
    emb, mask, known = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    E, alpha = pool(emb, mask, known)
    assert E.shape == (2, 3, 2, 16) and alpha.shape == (2, 3, 2, 4)
    torch.testing.assert_close(alpha[:, :, 0].sum(-1), torch.ones(2, 3))
    assert torch.all(alpha[:, :, 0, 2:] == 0)
    assert torch.all(alpha[:, :, 1] == 0)


def test_empty_bucket_uses_learned_vector():
    emb, mask, known = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    with torch.no_grad():
        pool.e_empty.fill_(0.5)
    E, _ = pool(emb, mask, known)
    assert torch.all(E[:, :, 1] == 0.5)


def test_time_known_flag_changes_attention():
    emb, mask, known = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    with torch.no_grad():
        pool.beta.fill_(3.0)
    _, alpha_known = pool(emb, mask, known)
    known2 = known.clone()
    known2[:, :, 0, 0] = 0.0
    _, alpha_unknown = pool(emb, mask, known2)
    assert torch.all(alpha_unknown[:, :, 0, 0] < alpha_known[:, :, 0, 0])


def test_text_branch_token_layout():
    emb, mask, known = make_inputs()
    branch = TextBranch(d_emb=16, d_model=8, text_window=3, d_att=8)
    T, alpha = branch(emb, mask, known)
    assert T.shape == (2, 6, 8) and T.dtype == torch.float32
    assert torch.isfinite(T).all()
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_text_branch.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.models.text_branch'`

- [ ] **Step 3: Escribir `src/models/text_branch.py`**

```python
"""Rama semántica: agregación ponderada por atención de artículos por vela (Sección 9.2).

Para cada (vela m, segmento s) con artículos e_1..e_K de FinBERT:
    e'_k = LayerNorm(e_k)
    s_k  = w^T tanh(W e'_k + b) + beta * time_known_k
    alpha = softmax enmascarado(s)
    E    = sum_k alpha_k e'_k
Un bucket vacío recibe el vector aprendible e_empty. Después T = W_p E +
seg_emb[s] + pos_emb[m], que distingue el sentimiento en horario del emitido
fuera de horario (absorción post-mercado) y la antigüedad de la vela.
"""
from __future__ import annotations

import torch
from torch import nn


class ArticleAttentionPooling(nn.Module):
    def __init__(self, d_emb: int = 768, d_att: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(d_emb)
        self.W = nn.Linear(d_emb, d_att)
        self.w = nn.Linear(d_att, 1, bias=False)
        self.beta = nn.Parameter(torch.zeros(1))
        self.e_empty = nn.Parameter(torch.zeros(d_emb))

    def forward(self, emb: torch.Tensor, mask: torch.Tensor, known: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.norm(emb.float())
        scores = self.w(torch.tanh(self.W(e))).squeeze(-1) + self.beta * known.float()  # (B, M, 2, K)
        scores = scores.masked_fill(~mask, -1e4)
        alpha = torch.softmax(scores, dim=-1) * mask.float()
        E = (alpha.unsqueeze(-1) * e).sum(dim=-2)  # (B, M, 2, d_emb)
        empty = ~mask.any(dim=-1, keepdim=True)
        E = torch.where(empty, self.e_empty.expand_as(E), E)
        return E, alpha


class TextBranch(nn.Module):
    def __init__(self, d_emb: int, d_model: int, text_window: int, d_att: int = 128):
        super().__init__()
        self.pool = ArticleAttentionPooling(d_emb, d_att)
        self.proj = nn.Linear(d_emb, d_model)
        self.seg_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(text_window, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, emb: torch.Tensor, mask: torch.Tensor, known: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        E, alpha = self.pool(emb, mask, known)
        B, M, S, _ = E.shape
        T = self.proj(E) + self.seg_emb.weight.view(1, 1, S, -1) + self.pos_emb[:M].view(1, M, 1, -1)
        return self.norm(T).reshape(B, M * S, -1), alpha
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_text_branch.py -v`
Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/models/text_branch.py tests/test_text_branch.py
git commit -m "feat(models): rama semántica con agregación por atención de artículos, segmento in/off y flag de hora

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 17: Fusión TTCA con compuerta

**Files:**
- Create: `src/models/fusion.py`
- Test: `tests/test_fusion.py`

**Interfaces:**
- Produces: `TextTimeCrossAttention(d_model, n_heads, dropout=0.0)` con `forward(H (B, L, d), T (B, N_t, d)) -> (F (B, L, d), gate (B, L, d), attn (B, L, N_t))`.

- [ ] **Step 1: Escribir el test**

`tests/test_fusion.py`:
```python
"""Tests de la fusión: roles Q/K/V estrictos, compuerta en (0, 1) y cierre de la vía de texto."""
import torch

from src.models.fusion import TextTimeCrossAttention


def test_shapes_and_gate_range():
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2)
    H, T = torch.randn(2, 5, 8), torch.randn(2, 6, 8)
    F, g, attn = fusion(H, T)
    assert F.shape == (2, 5, 8) and g.shape == (2, 5, 8) and attn.shape == (2, 5, 6)
    assert torch.all(g > 0) and torch.all(g < 1)
    torch.testing.assert_close(attn.sum(-1), torch.ones(2, 5))


def test_text_is_only_keys_and_values():
    # permutar los tokens de texto no cambia la salida (K/V sin posición); permutar el tiempo sí (Q)
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2).eval()
    H, T = torch.randn(2, 5, 8), torch.randn(2, 6, 8)
    F, _, _ = fusion(H, T)
    F_perm_text, _, _ = fusion(H, T[:, torch.randperm(6)])
    torch.testing.assert_close(F, F_perm_text)
    perm = torch.tensor([4, 3, 2, 1, 0])
    F_perm_time, _, _ = fusion(H[:, perm], T)
    torch.testing.assert_close(F_perm_time, F[:, perm])


def test_closed_gate_reduces_to_layernorm_of_H():
    torch.manual_seed(0)
    fusion = TextTimeCrossAttention(d_model=8, n_heads=2).eval()
    with torch.no_grad():
        fusion.gate.bias.fill_(-30.0)
    H, T = torch.randn(2, 5, 8), torch.randn(2, 6, 8)
    F, g, _ = fusion(H, T)
    assert g.max() < 1e-6
    torch.testing.assert_close(F, fusion.norm(H), atol=1e-5, rtol=1e-5)
    F2, _, _ = fusion(H, T * 10)
    torch.testing.assert_close(F, F2, atol=1e-5, rtol=1e-5)
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fusion.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.models.fusion'`

- [ ] **Step 3: Escribir `src/models/fusion.py`**

```python
"""Text-Time Cross-Modal Attention con compuerta (Sección 9.3 de la spec).

    Q = W_Q H (solo temporal),  K = W_K T,  V = W_V T (solo texto)
    C = softmax(Q K^T / sqrt(d_k)) V
    g = sigmoid(W_g [H ; C] + b_g)
    F = LayerNorm(H + g ⊙ C)

Los roles quedan garantizados por construcción: `nn.MultiheadAttention`
recibe H como query y T como key y value. La compuerta elemento a elemento
permite anular la señal de texto en periodos de ruido mediático; su media se
registra como `text_gate_mean` en cada época.
"""
from __future__ import annotations

import torch
from torch import nn


class TextTimeCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: torch.Tensor, T: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C, attn = self.mha(query=H, key=T, value=T, need_weights=True, average_attn_weights=True)
        g = torch.sigmoid(self.gate(torch.cat([H, C], dim=-1)))
        F = self.norm(H + self.dropout(g * C))
        return F, g, attn
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_fusion.py -v`
Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/models/fusion.py tests/test_fusion.py
git commit -m "feat(models): fusión TTCA con queries temporales, keys/values de texto y compuerta sigmoide

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 18: Cabezales, pérdida MTL y modelo híbrido

**Files:**
- Create: `src/models/heads.py`, `src/models/losses.py`, `src/models/hybrid.py`
- Test: `tests/test_hybrid.py`

**Interfaces:**
- Produces: `MultiHorizonHeads(d_model, n_horizons=2, dropout=0.1)` con `forward(f (B, d)) -> (B, n_horizons)`.
- Produces: `UncertaintyWeightedHuber(n_tasks=2, base_weights=(1.0, 1.0), delta=1.0, lambda_syn=0.3)` con `forward(pred (B, T), target (B, T), is_synthetic: Tensor bool (B,) | None) -> (total: Tensor escalar, task_losses: Tensor (T,) sin gradiente)`; atributo `log_vars: nn.Parameter (T,)`.
- Produces: `HybridModel(n_vars, d_model, n_heads, dropout, d_emb, text_window, d_att_text, n_horizons=2)` con `forward(x_num, text_emb, text_mask, text_known) -> dict` con claves `pred (B, 2)`, `gate_mean` (escalar), `gate_sample (B,)`, `vsn_weights (B, L, n_vars)`, `article_attn`, `cross_attn`; `build_model(cfg, n_vars) -> HybridModel`; `count_parameters(model) -> int`.

- [ ] **Step 1: Escribir el test**

`tests/test_hybrid.py`:
```python
"""Tests de cabezales, pérdida con Uncertainty Weighting y modelo híbrido end-to-end."""
import torch

from src.config import load_config
from src.models.heads import MultiHorizonHeads
from src.models.hybrid import HybridModel, build_model, count_parameters
from src.models.losses import UncertaintyWeightedHuber


def test_heads_shape():
    heads = MultiHorizonHeads(d_model=8, n_horizons=2)
    assert heads(torch.randn(4, 8)).shape == (4, 2)


def test_uncertainty_weights_move_and_lambda_syn_scales():
    torch.manual_seed(0)
    crit = UncertaintyWeightedHuber(n_tasks=2, base_weights=(1.0, 1.0), delta=1.0, lambda_syn=0.3)
    pred, target = torch.randn(8, 2), torch.randn(8, 2)
    real = torch.zeros(8, dtype=torch.bool)
    total_real, task = crit(pred, target, real)
    total_syn, _ = crit(pred, target, ~real)
    assert task.shape == (2,) and not task.requires_grad
    torch.testing.assert_close(total_syn, total_real * 0.3)  # con s_h = 0 el escalado es exacto
    opt = torch.optim.SGD(crit.parameters(), lr=0.1)
    total_real.backward()
    opt.step()
    assert not torch.allclose(crit.log_vars, torch.zeros(2))


def test_hybrid_forward_backward():
    torch.manual_seed(0)
    model = HybridModel(n_vars=5, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    B, L, M, K = 2, 6, 3, 4
    out = model(
        x_num=torch.randn(B, L, 5),
        text_emb=torch.randn(B, M, 2, K, 16).half(),
        text_mask=torch.rand(B, M, 2, K) > 0.5,
        text_known=torch.ones(B, M, 2, K),
    )
    assert out["pred"].shape == (B, 2) and out["vsn_weights"].shape == (B, L, 5)
    assert 0.0 < float(out["gate_mean"]) < 1.0
    out["pred"].sum().backward()
    assert count_parameters(model) > 0


def test_build_model_from_smoke_config():
    cfg = load_config("configs/smoke.yaml")
    model = build_model(cfg, n_vars=7)
    assert isinstance(model, HybridModel)
    assert model.text.pos_emb.shape[0] == cfg.news.text_window
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_hybrid.py -v`
Expected: FAIL con `ModuleNotFoundError`

- [ ] **Step 3: Escribir `src/models/heads.py`**

```python
"""Cabezales de regresión multitarea: una GRN compartida y una salida lineal por horizonte."""
from __future__ import annotations

import torch
from torch import nn

from src.models.layers import GatedResidualNetwork


class MultiHorizonHeads(nn.Module):
    def __init__(self, d_model: int, n_horizons: int = 2, dropout: float = 0.1):
        super().__init__()
        self.shared = GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.outputs = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_horizons)])

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        h = self.shared(f)
        return torch.cat([head(h) for head in self.outputs], dim=-1)
```

- [ ] **Step 4: Escribir `src/models/losses.py`**

```python
"""Pérdida multitarea: Huber ponderada con Uncertainty Weighting (Kendall et al., 2018).

Con s_h = log sigma_h^2 aprendible por horizonte:
    L = sum_h [ exp(-s_h) * w_h * Huber_delta(y_h_hat, y_h) + s_h / 2 ]
El primer término reduce el peso de la tarea más ruidosa; el segundo evita
que s_h crezca sin límite. Las muestras sintéticas del GAN se ponderan por
lambda_syn para que actúen como regularización y no como señal principal.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class UncertaintyWeightedHuber(nn.Module):
    def __init__(self, n_tasks: int = 2, base_weights=(1.0, 1.0), delta: float = 1.0, lambda_syn: float = 0.3):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))
        self.register_buffer("base_weights", torch.tensor(base_weights, dtype=torch.float32))
        self.delta, self.lambda_syn = delta, lambda_syn

    def forward(self, pred: torch.Tensor, target: torch.Tensor, is_synthetic: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        per_sample = F.huber_loss(pred.float(), target.float(), reduction="none", delta=self.delta)  # (B, T)
        if is_synthetic is not None:
            weight = torch.ones(per_sample.size(0), dtype=per_sample.dtype, device=per_sample.device)
            weight[is_synthetic.bool()] = self.lambda_syn
            per_sample = per_sample * weight.unsqueeze(-1)
        task = per_sample.mean(dim=0)  # (T,)
        total = (torch.exp(-self.log_vars) * self.base_weights * task + 0.5 * self.log_vars).sum()
        return total, task.detach()
```

- [ ] **Step 5: Escribir `src/models/hybrid.py`**

```python
"""Ensamblado end-to-end: TFT (Q) + rama de texto (K, V) + TTCA con gate + cabezales MTL."""
from __future__ import annotations

import torch
from torch import nn

from src.config import Config
from src.models.fusion import TextTimeCrossAttention
from src.models.heads import MultiHorizonHeads
from src.models.text_branch import TextBranch
from src.models.tft import TFTEncoder


class HybridModel(nn.Module):
    def __init__(self, n_vars: int, d_model: int, n_heads: int, dropout: float, d_emb: int, text_window: int, d_att_text: int, n_horizons: int = 2):
        super().__init__()
        self.tft = TFTEncoder(n_vars, d_model, n_heads, dropout)
        self.text = TextBranch(d_emb, d_model, text_window, d_att_text)
        self.fusion = TextTimeCrossAttention(d_model, n_heads, dropout)
        self.heads = MultiHorizonHeads(d_model, n_horizons, dropout)

    def forward(self, x_num: torch.Tensor, text_emb: torch.Tensor, text_mask: torch.Tensor, text_known: torch.Tensor) -> dict[str, torch.Tensor]:
        H, vsn_weights = self.tft(x_num)
        T, article_attn = self.text(text_emb, text_mask, text_known)
        fused, gate, cross_attn = self.fusion(H, T)
        pred = self.heads(fused[:, -1])
        return {
            "pred": pred, "gate_mean": gate.mean(), "gate_sample": gate.mean(dim=(1, 2)),
            "vsn_weights": vsn_weights, "article_attn": article_attn, "cross_attn": cross_attn,
        }


def build_model(cfg: Config, n_vars: int) -> HybridModel:
    return HybridModel(
        n_vars=n_vars, d_model=cfg.model.d_model, n_heads=cfg.model.n_heads, dropout=cfg.model.dropout,
        d_emb=cfg.model.d_emb, text_window=cfg.news.text_window, d_att_text=cfg.model.d_att_text,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

- [ ] **Step 6: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_hybrid.py -v`
Expected: 4 PASSED

- [ ] **Step 7: Suite completa y commit**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: todo PASSED

```bash
git add src/models/heads.py src/models/losses.py src/models/hybrid.py tests/test_hybrid.py
git commit -m "feat(models): cabezales multihorizonte, Huber con Uncertainty Weighting y modelo híbrido end-to-end

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 6: Módulo generativo

### Task 19: TimeGAN condicional con crítico WGAN-GP

**Files:**
- Create: `src/models/timegan.py`
- Test: `tests/test_timegan.py`

**Interfaces:**
- Produces: `TimeGAN(n_features, d_emb=768, n_vol_bins=10, d_cond_proj=64, d_z=32, hidden=32, d_noise=32)` con métodos `critic(z (B, T, d_z), c_raw (B, 2*d_emb + n_vol_bins)) -> (B,)`, `generate_latent(c_raw, seq_len) -> (B, seq_len, d_z)`, submódulos `embedder, recovery, supervisor, generator`; `GanConfig` (dataclass con `n_critic, lambda_gp, eta_supervised, eta_moment, epochs_ae, epochs_sup, epochs_joint, batch_size, lr` y classmethod `from_config(cfg_gan)`); `gradient_penalty(model, z_real, z_fake, c_raw) -> Tensor`; `train_timegan(model, X: np.ndarray (N, T, F), C: np.ndarray (N, d_raw), cfg: GanConfig, device, log_fn=None, seed=0) -> dict[str, list[float]]` con claves `recon, sup, critic, gen`; `sample_sequences(model, C_raw, seq_len, device, batch_size=256, seed=0) -> np.ndarray (n, seq_len, F)`; `vol_bin_edges(vol, n_bins) -> np.ndarray`; `vol_bins(vol, edges) -> np.ndarray`; `build_conditions(mean_cls (N, 2, d), positions, bins (N,), n_bins, force_bin=None) -> np.ndarray (n, 2d + n_bins) float32`; `build_gan_sequences(x_scaled (N, F), positions, lookback, horizon) -> np.ndarray (n, L+H, F)`; `targets_from_sequences(seq, ret_col, ret_mean, ret_std, lookback, horizon) -> np.ndarray (n, 2)`; `discriminative_score(real, synth, epochs=5, device="cpu", seed=0) -> float`.

- [ ] **Step 1: Escribir el test**

`tests/test_timegan.py`:
```python
"""Tests del TimeGAN: penalización de gradiente, entrenamiento corto, muestreo, condiciones y targets."""
import numpy as np
import torch

from src.models.timegan import (
    GanConfig, TimeGAN, build_conditions, build_gan_sequences, discriminative_score, gradient_penalty,
    sample_sequences, targets_from_sequences, train_timegan, vol_bin_edges, vol_bins,
)

D_EMB, N_BINS = 4, 2


def make_model():
    return TimeGAN(n_features=3, d_emb=D_EMB, n_vol_bins=N_BINS, d_cond_proj=4, d_z=4, hidden=4, d_noise=4)


def test_gradient_penalty_is_finite_and_nonnegative():
    torch.manual_seed(0)
    model = make_model()
    z_real, z_fake = torch.randn(6, 8, 4), torch.randn(6, 8, 4)
    c = torch.randn(6, 2 * D_EMB + N_BINS)
    gp = gradient_penalty(model, z_real, z_fake, c)
    assert torch.isfinite(gp) and gp.item() >= 0.0
    gp.backward()  # doble backward a través de la GRU del crítico
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_and_sample_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 8, 3)).astype(np.float32)
    C = rng.normal(size=(16, 2 * D_EMB + N_BINS)).astype(np.float32)
    cfg = GanConfig(n_critic=1, lambda_gp=10.0, eta_supervised=1.0, eta_moment=0.1, epochs_ae=1, epochs_sup=1, epochs_joint=1, batch_size=8, lr=1e-3)
    model = make_model()
    history = train_timegan(model, X, C, cfg, device="cpu")
    assert set(history) == {"recon", "sup", "critic", "gen"} and all(len(v) == 1 for v in history.values())
    synth = sample_sequences(model, C[:5], seq_len=8, device="cpu")
    assert synth.shape == (5, 8, 3) and np.isfinite(synth).all()


def test_conditions_bins_and_sequences():
    vol = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    edges = vol_bin_edges(vol, n_bins=2)
    bins = vol_bins(vol, edges)
    assert bins.min() == 0 and bins.max() == 1 and bins[0] == 0 and bins[-1] == 1
    mean_cls = np.arange(10 * 2 * D_EMB, dtype=np.float32).reshape(10, 2, D_EMB)
    cond = build_conditions(mean_cls, positions=np.array([1, 9]), bins=bins, n_bins=2)
    assert cond.shape == (2, 2 * D_EMB + 2)
    np.testing.assert_allclose(cond[0, :D_EMB], mean_cls[1, 0])
    assert cond[0, -2:].tolist() == [1.0, 0.0] and cond[1, -2:].tolist() == [0.0, 1.0]
    forced = build_conditions(mean_cls, np.array([1]), bins, 2, force_bin=1)
    assert forced[0, -2:].tolist() == [0.0, 1.0]
    x = np.arange(40, dtype=np.float32).reshape(20, 2)
    seqs = build_gan_sequences(x, positions=np.array([4, 5]), lookback=3, horizon=2)
    assert seqs.shape == (2, 5, 2)
    np.testing.assert_allclose(seqs[0, :, 0], x[2:7, 0])


def test_targets_from_sequences():
    seq = np.zeros((1, 6, 2), dtype=np.float32)
    seq[0, :, 1] = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]  # canal ret_1 estandarizado
    y = targets_from_sequences(seq, ret_col=1, ret_mean=0.5, ret_std=2.0, lookback=3, horizon=3)
    np.testing.assert_allclose(y[0], [2.5, 2.5 + 4.5 + 6.5])


def test_discriminative_score_in_unit_interval():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(40, 6, 3)).astype(np.float32)
    synth = rng.normal(size=(40, 6, 3)).astype(np.float32)
    score = discriminative_score(real, synth, epochs=1)
    assert 0.0 <= score <= 1.0
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_timegan.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.models.timegan'`

- [ ] **Step 3: Escribir `src/models/timegan.py`**

```python
"""TimeGAN condicional con crítico Wasserstein y penalización de gradiente (Sección 10 de la spec).

Componentes GRU sobre secuencias X de longitud L + H (Yoon et al., 2019):
  embedder e: X -> Z,  recovery r: Z -> X  (autoencoder al espacio latente)
  supervisor s: Z_{1..t} -> Z_{t+1}        (dinámica temporal en el latente)
  generator g: (ruido, c) -> Z,  critic D: (Z, c) -> R  (sin sigmoide)

Condición c = [media [CLS] in, media [CLS] off, one-hot decil de volatilidad],
proyectada por capas propias del generador y del crítico (no compartidas,
para que el juego adversario no mezcle gradientes).

Fases: (1) reconstrucción min ||X - r(e(X))||²; (2) supervisada
min ||e(X)_{t+1} - s(e(X)_{1..t})||²; (3) conjunta con WGAN-GP:
  crítico:   E[D(g)] - E[D(e(X))] + λ_GP E[(||∇ D(ẑ)|| - 1)²],  ẑ = ε z + (1-ε) g
  generador: -E[D(g)] + η_s L_sup + η_m (|μ_real - μ_syn| + |σ_real - σ_syn|)
La penalización de gradiente impone la condición 1-Lipschitz del crítico sin
recorte de pesos (Gulrajani et al., 2017).

Nota: la penalización requiere doble backward a través de la GRU del
crítico; cuDNN no lo soporta, por eso ese forward se ejecuta con cuDNN
desactivado.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GRUBlock(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h)


class CondProjector(nn.Module):
    def __init__(self, d_emb: int, n_vol_bins: int, d_cond_proj: int):
        super().__init__()
        self.d_emb = d_emb
        self.proj_in = nn.Linear(d_emb, d_cond_proj)
        self.proj_off = nn.Linear(d_emb, d_cond_proj)
        self.d_out = 2 * d_cond_proj + n_vol_bins

    def forward(self, c_raw: torch.Tensor) -> torch.Tensor:
        e_in, e_off, vol = c_raw[:, : self.d_emb], c_raw[:, self.d_emb : 2 * self.d_emb], c_raw[:, 2 * self.d_emb :]
        return torch.cat([self.proj_in(e_in), self.proj_off(e_off), vol], dim=-1)


class TimeGAN(nn.Module):
    def __init__(self, n_features: int, d_emb: int = 768, n_vol_bins: int = 10, d_cond_proj: int = 64, d_z: int = 32, hidden: int = 32, d_noise: int = 32):
        super().__init__()
        self.n_features, self.d_z, self.d_noise = n_features, d_z, d_noise
        self.cond_g = CondProjector(d_emb, n_vol_bins, d_cond_proj)
        self.cond_d = CondProjector(d_emb, n_vol_bins, d_cond_proj)
        d_cond = self.cond_g.d_out
        self.embedder = GRUBlock(n_features, hidden, d_z)
        self.recovery = GRUBlock(d_z, hidden, n_features)
        self.supervisor = GRUBlock(d_z, hidden, d_z)
        self.generator = GRUBlock(d_noise + d_cond, hidden, d_z)
        self.critic_gru = nn.GRU(d_z + d_cond, hidden, batch_first=True)
        self.critic_fc = nn.Linear(hidden, 1)

    @staticmethod
    def _broadcast(c: torch.Tensor, seq_len: int) -> torch.Tensor:
        return c.unsqueeze(1).expand(-1, seq_len, -1)

    def critic(self, z: torch.Tensor, c_raw: torch.Tensor) -> torch.Tensor:
        c = self.cond_d(c_raw)
        h, _ = self.critic_gru(torch.cat([z, self._broadcast(c, z.size(1))], dim=-1))
        return self.critic_fc(h[:, -1]).squeeze(-1)

    def generate_latent(self, c_raw: torch.Tensor, seq_len: int) -> torch.Tensor:
        c = self.cond_g(c_raw)
        noise = torch.randn(c.size(0), seq_len, self.d_noise, device=c.device)
        e_hat = self.generator(torch.cat([noise, self._broadcast(c, seq_len)], dim=-1))
        return self.supervisor(e_hat)

    def critic_parameters(self):
        return list(self.critic_gru.parameters()) + list(self.critic_fc.parameters()) + list(self.cond_d.parameters())

    def generator_parameters(self):
        return list(self.generator.parameters()) + list(self.supervisor.parameters()) + list(self.cond_g.parameters())

    def autoencoder_parameters(self):
        return list(self.embedder.parameters()) + list(self.recovery.parameters())


@dataclass
class GanConfig:
    n_critic: int = 5
    lambda_gp: float = 10.0
    eta_supervised: float = 1.0
    eta_moment: float = 0.1
    epochs_ae: int = 20
    epochs_sup: int = 20
    epochs_joint: int = 50
    batch_size: int = 128
    lr: float = 1e-3

    @classmethod
    def from_config(cls, cfg_gan) -> "GanConfig":
        return cls(
            n_critic=cfg_gan.n_critic, lambda_gp=cfg_gan.lambda_gp, eta_supervised=cfg_gan.eta_supervised,
            eta_moment=cfg_gan.eta_moment, epochs_ae=cfg_gan.epochs_ae, epochs_sup=cfg_gan.epochs_sup,
            epochs_joint=cfg_gan.epochs_joint, batch_size=cfg_gan.batch_size, lr=cfg_gan.lr,
        )


def supervised_loss(model: TimeGAN, z: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(model.supervisor(z)[:, :-1], z[:, 1:])


def gradient_penalty(model: TimeGAN, z_real: torch.Tensor, z_fake: torch.Tensor, c_raw: torch.Tensor) -> torch.Tensor:
    eps = torch.rand(z_real.size(0), 1, 1, device=z_real.device)
    z_hat = (eps * z_real + (1.0 - eps) * z_fake).detach().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):
        d_hat = model.critic(z_hat, c_raw)
    grads = torch.autograd.grad(d_hat.sum(), z_hat, create_graph=True)[0]
    return ((grads.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()


def moment_loss(x_fake: torch.Tensor, x_real: torch.Tensor) -> torch.Tensor:
    mean_gap = (x_fake.mean(dim=(0, 1)) - x_real.mean(dim=(0, 1))).abs().mean()
    std_gap = (x_fake.std(dim=(0, 1)) - x_real.std(dim=(0, 1))).abs().mean()
    return mean_gap + std_gap


def train_timegan(model: TimeGAN, X: np.ndarray, C: np.ndarray, cfg: GanConfig, device: str, log_fn: Callable[[str, float, int], None] | None = None, seed: int = 0) -> dict[str, list[float]]:
    torch.manual_seed(seed)
    model.to(device).train()
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
    C_t = torch.as_tensor(np.asarray(C, dtype=np.float32))
    n = len(X_t)
    batch_size = min(cfg.batch_size, n)
    n_batches = max(n // batch_size, 1)

    def batches():
        perm = torch.randperm(n)
        for s in range(0, n_batches * batch_size, batch_size):
            idx = perm[s : s + batch_size]
            yield X_t[idx].to(device), C_t[idx].to(device)

    opt_ae = torch.optim.Adam(model.autoencoder_parameters(), lr=cfg.lr)
    opt_sup = torch.optim.Adam(list(model.embedder.parameters()) + list(model.supervisor.parameters()), lr=cfg.lr)
    opt_g = torch.optim.Adam(model.generator_parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(model.critic_parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    history: dict[str, list[float]] = {"recon": [], "sup": [], "critic": [], "gen": []}

    def log(name: str, value: float, step: int) -> None:
        if log_fn is not None:
            log_fn(name, value, step)

    for epoch in range(cfg.epochs_ae):  # fase 1: reconstrucción
        total = 0.0
        for x, _ in batches():
            model.zero_grad(set_to_none=True)
            loss = F.mse_loss(model.recovery(model.embedder(x)), x)
            loss.backward()
            opt_ae.step()
            total += loss.item()
        history["recon"].append(total / n_batches)
        log("gan/recon", history["recon"][-1], epoch)

    for epoch in range(cfg.epochs_sup):  # fase 2: supervisada
        total = 0.0
        for x, _ in batches():
            model.zero_grad(set_to_none=True)
            loss = supervised_loss(model, model.embedder(x))
            loss.backward()
            opt_sup.step()
            total += loss.item()
        history["sup"].append(total / n_batches)
        log("gan/sup", history["sup"][-1], epoch)

    for epoch in range(cfg.epochs_joint):  # fase 3: conjunta con WGAN-GP
        total_d, total_g = 0.0, 0.0
        for x, c in batches():
            seq_len = x.size(1)
            for _ in range(cfg.n_critic):
                with torch.no_grad():
                    z_real = model.embedder(x)
                    z_fake = model.generate_latent(c, seq_len)
                model.zero_grad(set_to_none=True)
                loss_d = model.critic(z_fake, c).mean() - model.critic(z_real, c).mean() + cfg.lambda_gp * gradient_penalty(model, z_real, z_fake, c)
                loss_d.backward()
                opt_d.step()
            z_real = model.embedder(x).detach()
            model.zero_grad(set_to_none=True)
            z_fake = model.generate_latent(c, seq_len)
            x_fake = model.recovery(z_fake)
            loss_g = -model.critic(z_fake, c).mean() + cfg.eta_supervised * supervised_loss(model, z_real) + cfg.eta_moment * moment_loss(x_fake, x)
            loss_g.backward()
            opt_g.step()
            model.zero_grad(set_to_none=True)
            z = model.embedder(x)
            loss_e = F.mse_loss(model.recovery(z), x) + 0.1 * supervised_loss(model, z)
            loss_e.backward()
            opt_ae.step()
            total_d += loss_d.item()
            total_g += loss_g.item()
        history["critic"].append(total_d / n_batches)
        history["gen"].append(total_g / n_batches)
        log("gan/critic", history["critic"][-1], epoch)
        log("gan/gen", history["gen"][-1], epoch)
    return history


@torch.no_grad()
def sample_sequences(model: TimeGAN, C_raw: np.ndarray, seq_len: int, device: str, batch_size: int = 256, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    model.to(device).eval()
    C_t = torch.as_tensor(np.asarray(C_raw, dtype=np.float32))
    out = []
    for s in range(0, len(C_t), batch_size):
        c = C_t[s : s + batch_size].to(device)
        out.append(model.recovery(model.generate_latent(c, seq_len)).cpu().numpy())
    model.train()
    return np.concatenate(out, axis=0)


def vol_bin_edges(vol: np.ndarray, n_bins: int) -> np.ndarray:
    return np.nanquantile(np.asarray(vol, dtype=float), np.linspace(0.0, 1.0, n_bins + 1)[1:-1])


def vol_bins(vol: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, np.asarray(vol, dtype=float), side="right").astype(np.int64)


def build_conditions(mean_cls: np.ndarray, positions: np.ndarray, bins: np.ndarray, n_bins: int, force_bin: int | None = None) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.int64)
    e_in, e_off = mean_cls[positions, 0], mean_cls[positions, 1]
    b = np.full(len(positions), force_bin, dtype=np.int64) if force_bin is not None else bins[positions]
    onehot = np.eye(n_bins, dtype=np.float32)[np.clip(b, 0, n_bins - 1)]
    return np.concatenate([e_in, e_off, onehot], axis=1).astype(np.float32)


def build_gan_sequences(x_scaled: np.ndarray, positions: np.ndarray, lookback: int, horizon: int) -> np.ndarray:
    """Para cada ancla t: x[t-L+1 : t+H+1], longitud L + H."""
    return np.stack([x_scaled[t - lookback + 1 : t + horizon + 1] for t in np.asarray(positions, dtype=np.int64)]).astype(np.float32)


def targets_from_sequences(seq: np.ndarray, ret_col: int, ret_mean: float, ret_std: float, lookback: int, horizon: int) -> np.ndarray:
    """y1 = ret[L], y_H = sum(ret[L : L+H]) sobre el canal de retorno desestandarizado."""
    ret = seq[:, :, ret_col] * ret_std + ret_mean
    y1 = ret[:, lookback]
    y_h = ret[:, lookback : lookback + horizon].sum(axis=1)
    return np.stack([y1, y_h], axis=1).astype(np.float32)


class _SequenceClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 16):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h[:, -1]).squeeze(-1)


def discriminative_score(real: np.ndarray, synth: np.ndarray, epochs: int = 5, device: str = "cpu", seed: int = 0) -> float:
    """Accuracy de un clasificador GRU real vs sintético en un 20 % reservado. Cerca de 0.5 es mejor."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = min(len(real), len(synth))
    X = torch.as_tensor(np.concatenate([real[:n], synth[:n]]), dtype=torch.float32)
    y = torch.as_tensor(np.concatenate([np.ones(n), np.zeros(n)]), dtype=torch.float32)
    perm = rng.permutation(2 * n)
    split = int(0.8 * 2 * n)
    train_idx, test_idx = torch.as_tensor(perm[:split]), torch.as_tensor(perm[split:])
    clf = _SequenceClassifier(X.size(-1)).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for _ in range(epochs):
        for s in range(0, len(train_idx), 64):
            idx = train_idx[s : s + 64]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(clf(X[idx].to(device)), y[idx].to(device))
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = (clf(X[test_idx].to(device)) > 0).float().cpu()
    return float((pred == y[test_idx]).float().mean())
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_timegan.py -v`
Expected: 5 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/models/timegan.py tests/test_timegan.py
git commit -m "feat(models): TimeGAN condicional con crítico WGAN-GP, muestreo de shocks y score discriminativo

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 7: Entrenamiento, evaluación y backtest

### Task 20: Métricas, señal por umbral y motor de backtest

**Files:**
- Create: `src/evaluation/metrics.py`, `src/backtesting/strategy.py`, `src/backtesting/engine.py`
- Test: `tests/test_metrics_backtest.py`

**Interfaces:**
- Produces: `regression_metrics(y_true, y_pred) -> dict[str, float]` con claves `mse, mae, r2, ic, diracc`; `metrics_by_horizon(y_true (n, 2), y_pred (n, 2), names=("h1", "h65")) -> dict` con claves `f"{metric}_{name}"`.
- Produces: `threshold_signal(pred, sigma, tau) -> np.ndarray` en `{-1, 0, 1}`; `overlapping_exposure(signal, horizon) -> np.ndarray`.
- Produces: `BacktestResult` (dataclass: `equity, strategy_returns, turnover: np.ndarray`, `metrics: dict[str, float]`); `run_backtest(ret_next, position, cost_bps=1.0, bars_per_year=3276) -> BacktestResult` con métricas `total_return, sharpe, max_drawdown, hit_rate, turnover_mean, exposure_mean, bh_total_return, bh_sharpe, bh_max_drawdown`.

- [ ] **Step 1: Escribir el test**

`tests/test_metrics_backtest.py`:
```python
"""Tests de métricas por horizonte, señal por umbral y P&L del backtest."""
import numpy as np

from src.backtesting.engine import run_backtest
from src.backtesting.strategy import overlapping_exposure, threshold_signal
from src.evaluation.metrics import metrics_by_horizon, regression_metrics


def test_regression_metrics_perfect_prediction():
    y = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    m = regression_metrics(y, y)
    assert m["mse"] == 0.0 and m["mae"] == 0.0 and abs(m["r2"] - 1.0) < 1e-12
    assert abs(m["ic"] - 1.0) < 1e-12 and m["diracc"] == 1.0
    by_h = metrics_by_horizon(np.stack([y, -y], 1), np.stack([y, y], 1))
    assert by_h["diracc_h1"] == 1.0 and by_h["diracc_h65"] == 0.0 and abs(by_h["ic_h65"] + 1.0) < 1e-12


def test_threshold_signal_and_overlap():
    assert threshold_signal(np.array([2.0, -2.0, 0.1]), sigma=1.0, tau=0.5).tolist() == [1.0, -1.0, 0.0]
    np.testing.assert_allclose(overlapping_exposure(np.array([1.0, 1.0, -1.0, -1.0]), horizon=2), [1.0, 1.0, 0.0, -1.0])


def test_backtest_perfect_and_null_signals():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 500)
    perfect = run_backtest(r, np.sign(r), cost_bps=0.0)
    assert perfect.metrics["total_return"] > 0 and perfect.metrics["hit_rate"] == 1.0
    assert perfect.metrics["max_drawdown"] == 0.0
    null = run_backtest(r, np.zeros_like(r), cost_bps=0.0)
    assert np.allclose(null.equity, 1.0) and null.metrics["sharpe"] == 0.0
    assert abs(null.metrics["bh_total_return"] - (np.exp(r.sum()) - 1)) < 1e-12


def test_costs_subtract_exactly():
    res = run_backtest(np.zeros(3), np.array([1.0, 1.0, 0.0]), cost_bps=10.0)
    np.testing.assert_allclose(res.turnover, [1.0, 0.0, 1.0])
    assert abs(res.equity[-1] - np.exp(-0.002)) < 1e-12
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_metrics_backtest.py -v`
Expected: FAIL con `ModuleNotFoundError`

- [ ] **Step 3: Escribir `src/evaluation/metrics.py`**

```python
"""Métricas de regresión por horizonte (Sección 12 de la spec), en unidades desestandarizadas."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) if len(y_true) else 0.0
    ic = float(spearmanr(y_true, y_pred)[0]) if len(y_true) > 2 and np.std(y_pred) > 0 and np.std(y_true) > 0 else float("nan")
    return {
        "mse": float(np.mean(err**2)) if len(err) else float("nan"),
        "mae": float(np.mean(np.abs(err))) if len(err) else float("nan"),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "ic": ic,
        "diracc": float(np.mean(np.sign(y_true) == np.sign(y_pred))) if len(err) else float("nan"),
    }


def metrics_by_horizon(y_true, y_pred, names: tuple[str, ...] = ("h1", "h65")) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    out: dict[str, float] = {}
    for j, name in enumerate(names):
        for metric, value in regression_metrics(y_true[:, j], y_pred[:, j]).items():
            out[f"{metric}_{name}"] = value
    return out
```

- [ ] **Step 4: Escribir `src/backtesting/strategy.py`**

```python
"""Señal long/short por umbral sobre la predicción normalizada (Sección 12 de la spec).

signal = +1 si y_hat / sigma > tau, -1 si < -tau, 0 en otro caso. Para el
horizonte a H velas, la exposición en t es la media de las señales emitidas
en [t-H+1, t]: posiciones solapadas de igual tamaño.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_signal(pred, sigma: float, tau: float) -> np.ndarray:
    z = np.asarray(pred, dtype=float) / float(sigma)
    return np.where(z > tau, 1.0, np.where(z < -tau, -1.0, 0.0))


def overlapping_exposure(signal, horizon: int) -> np.ndarray:
    return pd.Series(np.asarray(signal, dtype=float)).rolling(horizon, min_periods=1).mean().to_numpy()
```

- [ ] **Step 5: Escribir `src/backtesting/engine.py`**

```python
"""Motor de backtest sobre retornos logarítmicos por vela.

retorno_estrategia_t = pos_t * ret_next_t - cost_bps * 1e-4 * |pos_t - pos_{t-1}|
donde ret_next_t es el retorno de la vela siguiente (el target y1 realizado).
Capital = exp(cumsum(retornos)). Sharpe anualizado con sqrt(bars_per_year).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BacktestResult:
    equity: np.ndarray
    strategy_returns: np.ndarray
    turnover: np.ndarray
    metrics: dict[str, float]


def _sharpe(returns: np.ndarray, bars_per_year: int) -> float:
    sd = float(np.std(returns))
    return float(np.mean(returns) / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0


def _max_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))


def run_backtest(ret_next, position, cost_bps: float = 1.0, bars_per_year: int = 3276) -> BacktestResult:
    r = np.asarray(ret_next, dtype=float)
    pos = np.asarray(position, dtype=float)
    prev = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev)
    strategy = pos * r - cost_bps * 1e-4 * turnover
    equity = np.exp(np.cumsum(strategy))
    bh_equity = np.exp(np.cumsum(r))
    active = pos != 0
    metrics = {
        "total_return": float(equity[-1] - 1.0),
        "sharpe": _sharpe(strategy, bars_per_year),
        "max_drawdown": _max_drawdown(equity),
        "hit_rate": float(np.mean(strategy[active] > 0)) if active.any() else float("nan"),
        "turnover_mean": float(np.mean(turnover)),
        "exposure_mean": float(np.mean(np.abs(pos))),
        "bh_total_return": float(bh_equity[-1] - 1.0),
        "bh_sharpe": _sharpe(r, bars_per_year),
        "bh_max_drawdown": _max_drawdown(bh_equity),
    }
    return BacktestResult(equity=equity, strategy_returns=strategy, turnover=turnover, metrics=metrics)
```

- [ ] **Step 6: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_metrics_backtest.py -v`
Expected: 4 PASSED

- [ ] **Step 7: Commit**

```bash
git add src/evaluation/metrics.py src/backtesting/strategy.py src/backtesting/engine.py tests/test_metrics_backtest.py
git commit -m "feat(evaluation,backtesting): métricas por horizonte, señal por umbral y motor de backtest con costos

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 21: Figuras y utilidades de MLflow

**Files:**
- Create: `src/visualization/plots.py`, `src/visualization/mlflow_utils.py`
- Test: `tests/test_visualization.py`

**Interfaces:**
- Produces (plots): `plot_ffd_search(table: pd.DataFrame, chosen_d: float, threshold: float = 0.05) -> Figure`; `plot_equity(equity_strategy, equity_bh, title: str = "") -> Figure`; `plot_pred_vs_real(y_true, y_pred, title: str = "") -> Figure`; `plot_vsn_importance(names: list[str], weights: np.ndarray) -> Figure`; `plot_gate_over_time(gate_values: np.ndarray, title: str = "") -> Figure`; `plot_gan_pca(real: np.ndarray, synth: np.ndarray) -> Figure`; `plot_gan_paths(real, synth, channel: int, n_paths: int = 5) -> Figure`.
- Produces (mlflow_utils): `log_figure(fig, artifact_path: str) -> None` (cierra la figura); `log_json(obj, artifact_path: str) -> None`; `log_dataframe(df, artifact_path: str) -> None` (CSV); `log_params_safe(params: dict) -> None` (trunca valores a 500 caracteres y registra en lotes de 100).

- [ ] **Step 1: Escribir el test**

`tests/test_visualization.py`:
```python
"""Tests de figuras (devuelven Figure con ejes) y de registro de artefactos en MLflow."""
import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.visualization import plots
from src.visualization.mlflow_utils import log_dataframe, log_figure, log_json, log_params_safe


def test_all_plots_return_figures():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"d": [0.0, 0.5, 1.0], "pvalue": [0.6, 0.01, 0.0], "corr": [1.0, 0.7, 0.1]})
    figs = [
        plots.plot_ffd_search(table, chosen_d=0.5),
        plots.plot_equity(np.cumprod(1 + rng.normal(0, 0.01, 50)), np.cumprod(1 + rng.normal(0, 0.01, 50)), "eq"),
        plots.plot_pred_vs_real(rng.normal(size=30), rng.normal(size=30), "h1"),
        plots.plot_vsn_importance(["a", "b", "c"], np.array([0.2, 0.5, 0.3])),
        plots.plot_gate_over_time(rng.uniform(size=40)),
        plots.plot_gan_pca(rng.normal(size=(20, 6, 3)), rng.normal(size=(20, 6, 3))),
        plots.plot_gan_paths(rng.normal(size=(20, 6, 3)), rng.normal(size=(20, 6, 3)), channel=0),
    ]
    for fig in figs:
        assert isinstance(fig, Figure) and len(fig.axes) >= 1


def test_mlflow_utils_log_artifacts_and_params(tmp_path):
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_posix())  # ruta simple: válida en Windows y Linux
    mlflow.set_experiment("test_viz")
    with mlflow.start_run() as run:
        log_figure(plots.plot_gate_over_time(np.linspace(0, 1, 10)), "figures/gate.png")
        log_json({"a": 1}, "meta/a.json")
        log_dataframe(pd.DataFrame({"x": [1, 2]}), "tables/x.csv")
        log_params_safe({"long": "y" * 1000, "n": 3})
    client = mlflow.MlflowClient()
    paths = {a.path for a in client.list_artifacts(run.info.run_id, "figures")}
    assert "figures/gate.png" in paths
    assert {a.path for a in client.list_artifacts(run.info.run_id, "meta")} == {"meta/a.json"}
    assert {a.path for a in client.list_artifacts(run.info.run_id, "tables")} == {"tables/x.csv"}
    params = client.get_run(run.info.run_id).data.params
    assert params["n"] == "3" and len(params["long"]) == 500
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_visualization.py -v`
Expected: FAIL con `ModuleNotFoundError`

- [ ] **Step 3: Escribir `src/visualization/plots.py`**

```python
"""Figuras con matplotlib (backend Agg). Cada función devuelve una Figure sin mostrarla."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402


def plot_ffd_search(table: pd.DataFrame, chosen_d: float, threshold: float = 0.05) -> Figure:
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(table["d"], table["pvalue"], marker="o", label="ADF p-valor")
    ax1.axhline(threshold, linestyle="--", color="gray", label=f"umbral {threshold}")
    ax1.axvline(chosen_d, linestyle=":", color="red", label=f"d elegido = {chosen_d:.2f}")
    ax1.set_xlabel("d")
    ax1.set_ylabel("p-valor ADF")
    ax2 = ax1.twinx()
    ax2.plot(table["d"], table["corr"], marker="s", color="green", label="corr con la serie original")
    ax2.set_ylabel("correlación")
    fig.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_equity(equity_strategy, equity_bh, title: str = "") -> Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.asarray(equity_strategy), label="estrategia")
    ax.plot(np.asarray(equity_bh), label="comprar y mantener", alpha=0.7)
    ax.set_title(title)
    ax.set_ylabel("capital")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_pred_vs_real(y_true, y_pred, title: str = "") -> Figure:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, color="red", linewidth=1)
    ax.set_xlabel("real")
    ax.set_ylabel("predicción")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_vsn_importance(names: list[str], weights: np.ndarray) -> Figure:
    order = np.argsort(weights)
    fig, ax = plt.subplots(figsize=(6, max(3, 0.3 * len(names))))
    ax.barh([names[i] for i in order], np.asarray(weights)[order])
    ax.set_xlabel("peso medio VSN")
    fig.tight_layout()
    return fig


def plot_gate_over_time(gate_values: np.ndarray, title: str = "media de la compuerta de texto") -> Figure:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(np.asarray(gate_values), linewidth=0.8)
    ax.set_ylim(0, 1)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_gan_pca(real: np.ndarray, synth: np.ndarray) -> Figure:
    flat_real = np.asarray(real).reshape(len(real), -1)
    flat_synth = np.asarray(synth).reshape(len(synth), -1)
    pca = PCA(n_components=2).fit(flat_real)
    pr, ps = pca.transform(flat_real), pca.transform(flat_synth)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pr[:, 0], pr[:, 1], s=8, alpha=0.5, label="real")
    ax.scatter(ps[:, 0], ps[:, 1], s=8, alpha=0.5, label="sintético")
    ax.legend()
    ax.set_title("PCA de secuencias reales vs sintéticas")
    fig.tight_layout()
    return fig


def plot_gan_paths(real, synth, channel: int, n_paths: int = 5) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, data, name in zip(axes, (real, synth), ("real", "sintético")):
        for path in np.asarray(data)[:n_paths]:
            ax.plot(path[:, channel], linewidth=0.8)
        ax.set_title(f"trayectorias {name} (canal {channel})")
    fig.tight_layout()
    return fig
```

- [ ] **Step 4: Escribir `src/visualization/mlflow_utils.py`**

```python
"""Registro de figuras, JSON, tablas y parámetros en MLflow."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from matplotlib.figure import Figure

MAX_PARAM_LEN = 500


def _log_temp_file(artifact_path: str, writer) -> None:
    artifact_path = artifact_path.replace("\\", "/")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(artifact_path).name
        writer(local)
        parent = str(Path(artifact_path).parent).replace("\\", "/")
        mlflow.log_artifact(str(local), artifact_path=None if parent in ("", ".") else parent)


def log_figure(fig: Figure, artifact_path: str) -> None:
    _log_temp_file(artifact_path, lambda p: fig.savefig(p, dpi=110))
    plt.close(fig)


def log_json(obj: Any, artifact_path: str) -> None:
    _log_temp_file(artifact_path, lambda p: p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8"))


def log_dataframe(df: pd.DataFrame, artifact_path: str) -> None:
    _log_temp_file(artifact_path, lambda p: df.to_csv(p, index=False))


def log_params_safe(params: dict[str, Any]) -> None:
    items = [(k, str(v)[:MAX_PARAM_LEN]) for k, v in params.items()]
    for start in range(0, len(items), 100):
        mlflow.log_params(dict(items[start : start + 100]))
```

- [ ] **Step 5: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_visualization.py -v`
Expected: 2 PASSED

- [ ] **Step 6: Commit**

```bash
git add src/visualization/plots.py src/visualization/mlflow_utils.py tests/test_visualization.py
git commit -m "feat(visualization): figuras de FFD, capital, predicción, VSN, compuerta y GAN; utilidades MLflow

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 22: Bundle de datos (sintético y real) y preparación de features por pliegue

**Files:**
- Create: `src/data/synthetic.py`, `src/features/pipeline.py`
- Modify: `tests/conftest.py` (importar `make_synthetic_ohlcv` desde `src.data.synthetic` en vez de definirla)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces (synthetic): `DataBundle` (dataclass: `ohlcv: pd.DataFrame`, `aligned: pd.DataFrame`, `probs: pd.DataFrame`, `emb: np.ndarray`, `bar_label: str`); `make_synthetic_ohlcv(grid, seed=0, vol=0.002) -> pd.DataFrame`; `make_synthetic_bundle(n_bars: int, n_articles: int, start: str, seed: int = 0, d_emb: int = 768) -> DataBundle`; `load_real_bundle(paths: DataPaths) -> DataBundle`.
- Produces (pipeline): `FeatureFrame` (dataclass: `features: pd.DataFrame`, `targets: pd.DataFrame`, `grid: pd.DataFrame`, `log_close: np.ndarray`); `build_feature_frame(bundle: DataBundle, cfg: Config, ffd_d: float | None = None) -> FeatureFrame` (columnas = indicadores + 8 de noticias + `ffd_logclose` si `ffd_d` no es None); `FoldData` (dataclass: `feature_names: list[str]`, `x_scaled: np.ndarray (N, F) float32`, `y_std: np.ndarray (N, 2) float32`, `train_pos, val_pos, test_pos: np.ndarray`, `feature_scaler: StandardScaler`, `target_scaler: TargetScaler`, `ret_col: int`, `ret_mean: float`, `ret_std: float`); `prepare_fold(frame: FeatureFrame, fold: FoldSplit, cfg: Config) -> FoldData`.

- [ ] **Step 1: Escribir el test**

`tests/test_pipeline.py`:
```python
"""Tests del bundle sintético y de la preparación de features por pliegue sin fuga."""
import numpy as np

from src.config import load_config
from src.data.synthetic import make_synthetic_bundle
from src.evaluation.purged_cv import first_index_at_or_after, purged_walk_forward
from src.features.indicators import INDICATOR_COLUMNS
from src.features.news_features import NEWS_FEATURE_COLUMNS
from src.features.pipeline import build_feature_frame, prepare_fold


def test_synthetic_bundle_is_consistent():
    bundle = make_synthetic_bundle(n_bars=300, n_articles=50, start="2021-01-04", seed=0, d_emb=16)
    assert len(bundle.ohlcv) == 300 and bundle.emb.shape == (50, 16) and bundle.emb.dtype == np.float16
    assert set(bundle.aligned["segment"]) <= {"in", "off"}
    assert (bundle.aligned["ts_utc"] < bundle.aligned["ts_close"]).all()
    assert set(bundle.probs.columns) == {"article_id", "p_pos", "p_neg", "p_neu"}
    assert (bundle.aligned["time_known"] == 0).any()


def test_feature_frame_and_fold_preparation():
    cfg = load_config("configs/smoke.yaml", overrides=["cv.lookback=20", "features.mrmr_k=4"])
    bundle = make_synthetic_bundle(n_bars=1500, n_articles=200, start="2021-01-04", seed=0, d_emb=16)
    frame = build_feature_frame(bundle, cfg, ffd_d=0.4)
    assert set(INDICATOR_COLUMNS) | set(NEWS_FEATURE_COLUMNS) | {"ffd_logclose"} == set(frame.features.columns)
    assert list(frame.targets.columns) == ["y1", "y65"] and len(frame.features) == 1500

    test_start = first_index_at_or_after(frame.grid["ts_close"], "2021-05-03")
    fold = purged_walk_forward(1500, test_start, n_folds=2, horizon=65, val_frac=0.1)[0]
    data = prepare_fold(frame, fold, cfg)
    always = cfg.features.always_include
    assert data.feature_names[: len(always)] == always and len(data.feature_names) == len(always) + 4
    assert data.x_scaled.shape == (1500, len(data.feature_names)) and data.y_std.shape == (1500, 2)
    assert data.train_pos.max() + 130 < data.test_pos.min() and data.val_pos.max() + 65 < data.test_pos.min()
    assert not np.isnan(data.x_scaled[data.train_pos]).any()
    assert abs(np.nanmean(data.y_std[data.train_pos].astype(np.float64), axis=0)).max() < 1e-4
    assert data.feature_names[data.ret_col] == "ret_1" and data.ret_std > 0
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v`
Expected: FAIL con `ModuleNotFoundError`

- [ ] **Step 3: Escribir `src/data/synthetic.py`**

```python
"""Bundle de datos: sintético en memoria (modo smoke) o real desde data_root.

El bundle sintético genera un paseo aleatorio OHLCV sobre una rejilla NYSE
real, artículos con timestamps uniformes (20 % a medianoche UTC, hora
desconocida), probabilidades Dirichlet y embeddings normales fp16. Permite
ejecutar el pipeline completo en CPU en menos de un minuto.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DataPaths
from src.data.alignment import align_news
from src.data.calendar import build_rth_grid
from src.data.embeddings import load_embeddings


@dataclass
class DataBundle:
    ohlcv: pd.DataFrame
    aligned: pd.DataFrame
    probs: pd.DataFrame
    emb: np.ndarray
    bar_label: str = "unknown"


def make_synthetic_ohlcv(grid: pd.DataFrame, seed: int = 0, vol: float = 0.002) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(grid)
    close = np.exp(np.log(300.0) + np.cumsum(rng.normal(0.0, vol, n)))
    open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(rng.normal(0, vol / 4, n))
    spread = np.abs(rng.normal(0, vol, n)) * close
    df = grid.copy()
    df["open"], df["close"] = open_, close
    df["high"] = np.maximum(open_, close) + spread
    df["low"] = np.minimum(open_, close) - spread
    df["volume"] = rng.lognormal(mean=13.0, sigma=0.4, size=n).astype("int64")
    df["imputed"] = False
    return df


def make_synthetic_bundle(n_bars: int, n_articles: int, start: str, seed: int = 0, d_emb: int = 768) -> DataBundle:
    rng = np.random.default_rng(seed)
    end = (pd.Timestamp(start) + pd.Timedelta(days=int(n_bars / 13 * 1.6) + 10)).strftime("%Y-%m-%d")
    grid = build_rth_grid(start, end).head(n_bars).reset_index(drop=True)
    if len(grid) < n_bars:
        raise ValueError("Rango de fechas insuficiente para n_bars")
    ohlcv = make_synthetic_ohlcv(grid, seed=seed)
    t0 = grid["ts_close"].iloc[0].tz_convert("UTC") - pd.Timedelta(days=1)
    t1 = grid["ts_close"].iloc[-1].tz_convert("UTC")
    ts = t0 + pd.to_timedelta(rng.uniform(0, (t1 - t0).total_seconds(), n_articles), unit="s")
    ts = pd.Series(ts).dt.floor("s")
    midnight = rng.uniform(size=n_articles) < 0.2
    ts = ts.where(~midnight, ts.dt.floor("D"))
    news = pd.DataFrame({"article_id": np.arange(n_articles), "ts_utc": ts, "time_known": (~midnight).astype("int8")})
    aligned = align_news(news, grid)
    probs_raw = rng.dirichlet(np.ones(3), size=n_articles).astype(np.float32)
    probs = pd.DataFrame({"article_id": np.arange(n_articles), "p_pos": probs_raw[:, 0], "p_neg": probs_raw[:, 1], "p_neu": probs_raw[:, 2]})
    emb = rng.normal(size=(n_articles, d_emb)).astype(np.float16)
    return DataBundle(ohlcv=ohlcv, aligned=aligned, probs=probs, emb=emb, bar_label="synthetic")


def load_real_bundle(paths: DataPaths) -> DataBundle:
    ohlcv = pd.read_parquet(paths.processed_ohlcv)
    aligned = pd.read_parquet(paths.news_aligned)
    probs = pd.read_parquet(paths.emb_probs)
    emb = load_embeddings(paths.emb_cls)
    meta = paths.processed_ohlcv.with_suffix(".meta.json")
    bar_label = json.loads(meta.read_text(encoding="utf-8")).get("bar_label", "unknown") if meta.exists() else "unknown"
    return DataBundle(ohlcv=ohlcv, aligned=aligned, probs=probs, emb=emb, bar_label=bar_label)
```

- [ ] **Step 4: Escribir `src/features/pipeline.py`**

```python
"""Construcción del marco de features y preparación por pliegue sin fuga (Secciones 7 y 8).

Por pliegue: el escalador de features y el `TargetScaler` se ajustan solo
con las filas de entrenamiento; mRMR se ajusta solo con entrenamiento; las
posiciones válidas exigen ventana completa sin NaN y targets definidos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.data.synthetic import DataBundle
from src.evaluation.purged_cv import FoldSplit
from src.features.dataset import valid_positions
from src.features.fracdiff import frac_diff_ffd
from src.features.indicators import compute_indicators
from src.features.mrmr import mrmr_select
from src.features.news_features import compute_news_features
from src.features.targets import TargetScaler, compute_targets


@dataclass
class FeatureFrame:
    features: pd.DataFrame
    targets: pd.DataFrame
    grid: pd.DataFrame
    log_close: np.ndarray


def build_feature_frame(bundle: DataBundle, cfg: Config, ffd_d: float | None = None) -> FeatureFrame:
    ohlcv = bundle.ohlcv.reset_index(drop=True)
    features = compute_indicators(ohlcv)
    news = compute_news_features(bundle.aligned, bundle.probs, ohlcv["ts_close"], halflife=cfg.features.news_halflife)
    features = pd.concat([features, news], axis=1)
    log_close = np.log(ohlcv["close"].to_numpy(dtype=float))
    if ffd_d is not None:
        features["ffd_logclose"] = frac_diff_ffd(log_close, ffd_d, cfg.features.ffd_tau)
    targets = compute_targets(ohlcv["close"], horizons=(1, cfg.cv.horizon_long))
    grid = ohlcv[["ts_close", "session_date", "bar_in_session", "bars_in_session"]].copy()
    return FeatureFrame(features=features, targets=targets, grid=grid, log_close=log_close)


@dataclass
class FoldData:
    feature_names: list[str]
    x_scaled: np.ndarray
    y_std: np.ndarray
    train_pos: np.ndarray
    val_pos: np.ndarray
    test_pos: np.ndarray
    feature_scaler: StandardScaler
    target_scaler: TargetScaler
    ret_col: int
    ret_mean: float
    ret_std: float


def prepare_fold(frame: FeatureFrame, fold: FoldSplit, cfg: Config) -> FoldData:
    all_cols = list(frame.features.columns)
    valid = valid_positions(frame.features.to_numpy(dtype=float), frame.targets.to_numpy(dtype=float), cfg.cv.lookback)
    train_pos = np.intersect1d(fold.train_idx, valid)
    val_pos = np.intersect1d(fold.val_idx, valid)
    test_pos = np.intersect1d(fold.test_idx, valid)
    if len(train_pos) == 0 or len(val_pos) == 0 or len(test_pos) == 0:
        raise ValueError(f"Pliegue {fold.fold} sin muestras válidas en alguno de los conjuntos")

    scaler = StandardScaler().fit(frame.features.iloc[train_pos].to_numpy(dtype=float))
    x_all = pd.DataFrame(scaler.transform(frame.features.to_numpy(dtype=float)), columns=all_cols)
    always = [c for c in cfg.features.always_include if c in all_cols]
    selected = mrmr_select(x_all.iloc[train_pos], frame.targets.iloc[train_pos].to_numpy(dtype=float), cfg.features.mrmr_k, always)
    target_scaler = TargetScaler.fit(frame.targets.iloc[train_pos].to_numpy(dtype=float))
    y_std = target_scaler.transform(frame.targets.to_numpy(dtype=float)).astype(np.float32)
    ret_all = all_cols.index("ret_1")
    return FoldData(
        feature_names=selected,
        x_scaled=x_all[selected].to_numpy(dtype=np.float32),
        y_std=y_std,
        train_pos=train_pos, val_pos=val_pos, test_pos=test_pos,
        feature_scaler=scaler, target_scaler=target_scaler,
        ret_col=selected.index("ret_1"),
        ret_mean=float(scaler.mean_[ret_all]), ret_std=float(scaler.scale_[ret_all]),
    )
```

- [ ] **Step 5: Actualizar `tests/conftest.py` para reutilizar el generador**

Reemplazar el contenido completo por:
```python
"""Fixtures compartidas: rejilla RTH pequeña y OHLCV sintético con su esquema."""
import pandas as pd
import pytest

from src.data.calendar import build_rth_grid
from src.data.synthetic import make_synthetic_ohlcv


@pytest.fixture(scope="session")
def grid_2021q1() -> pd.DataFrame:
    return build_rth_grid("2021-01-04", "2021-03-31")


@pytest.fixture
def synthetic_ohlcv(grid_2021q1) -> pd.DataFrame:
    return make_synthetic_ohlcv(grid_2021q1)
```

- [ ] **Step 6: Ejecutar la suite completa y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest -q`
Expected: todo PASSED (incluidos los 2 nuevos de `test_pipeline.py`)

- [ ] **Step 7: Commit**

```bash
git add src/data/synthetic.py src/features/pipeline.py tests/conftest.py tests/test_pipeline.py
git commit -m "feat: bundle sintético y real, marco de features y preparación por pliegue sin fuga

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 23: Bucle de entrenamiento por pliegue

**Files:**
- Create: `src/models/trainer.py`
- Test: `tests/test_trainer.py`

**Interfaces:**
- Consumes: `HybridModel` (Tarea 18), `UncertaintyWeightedHuber` (18), `HybridDataset`/`MixedBatchSampler` (13), `metrics_by_horizon` (20), `TargetScaler` (10).
- Produces: `LogFn = Callable[[str, float, int], None]`; `train_one_fold(model, criterion, train_loader, val_loader, sampler, cfg_train, device: str, ckpt_path: Path, log_metric: LogFn, target_scaler: TargetScaler) -> list[dict]` (historial por época; deja el modelo con los mejores pesos); `predict(model, loader, device: str, use_amp: bool = False) -> dict` con `pred (n, 2)`, `y (n, 2)`, `gate (n,)`, `vsn (n_vars,)` en numpy; `save_checkpoint(model, criterion, path, epoch, score)`; `load_checkpoint(model, criterion, path, device) -> dict`.

Métricas registradas por época (con `step = epoch`): `train/loss_total`, `train/huber_h1`, `train/huber_h65`, `train/gate_mean`, `val/huber_h1`, `val/huber_h65`, `val/{mse,mae,r2,ic,diracc}_{h1,h65}`, `val/score`, `text_gate_mean`, `uw_s_h1`, `uw_s_h65`, `lr`.

- [ ] **Step 1: Escribir el test**

`tests/test_trainer.py`:
```python
"""Test del bucle de entrenamiento en CPU con datos diminutos: checkpoint, historial y métricas registradas."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.features.dataset import HybridDataset, MixedBatchSampler, build_article_index
from src.features.targets import TargetScaler
from src.models.hybrid import HybridModel
from src.models.losses import UncertaintyWeightedHuber
from src.models.trainer import load_checkpoint, predict, train_one_fold


class TrainCfg:
    lr, weight_decay, max_epochs, warmup_epochs, patience, grad_clip, amp = 1e-3, 1e-4, 2, 0, 5, 1.0, False


def test_train_one_fold_saves_checkpoint_and_logs(tmp_path, grid_2021q1):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ts = grid_2021q1["ts_close"].head(120)
    aligned = pd.DataFrame({
        "article_id": np.arange(10), "ts_utc": pd.to_datetime(["2021-01-04 12:00"] * 10, utc=True),
        "ts_close": [ts.iloc[i] for i in range(20, 30)], "segment": ["in"] * 10, "time_known": [1] * 10,
    })
    art_idx, art_known = build_article_index(aligned, ts, k_in=2, k_off=2)
    emb = rng.normal(size=(10, 16)).astype(np.float16)
    x = rng.normal(size=(120, 4)).astype(np.float32)
    y = rng.normal(size=(120, 2)).astype(np.float32)
    train_pos, val_pos = np.arange(10, 70), np.arange(80, 110)
    train_ds = HybridDataset(x, y, train_pos, art_idx, art_known, emb, lookback=8, text_window=3)
    val_ds = HybridDataset(x, y, val_pos, art_idx, art_known, emb, lookback=8, text_window=3)
    sampler = MixedBatchSampler(len(train_pos), 0, batch_size=16, rho=0.0, seed=0)
    train_loader = DataLoader(train_ds, batch_sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=16)
    model = HybridModel(n_vars=4, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    criterion = UncertaintyWeightedHuber()
    logged = []
    ckpt = tmp_path / "model_best.pt"
    history = train_one_fold(model, criterion, train_loader, val_loader, sampler, TrainCfg, "cpu", ckpt, lambda n, v, s: logged.append((n, v, s)), TargetScaler.fit(y))
    assert len(history) == 2 and ckpt.exists()
    names = {n for n, _, _ in logged}
    assert {"train/loss_total", "val/huber_h1", "val/huber_h65", "val/ic_h1", "val/ic_h65", "text_gate_mean", "uw_s_h1", "uw_s_h65", "lr"} <= names
    out = predict(model, val_loader, "cpu")
    assert out["pred"].shape == (30, 2) and out["y"].shape == (30, 2) and out["gate"].shape == (30,) and out["vsn"].shape == (4,)
    fresh = HybridModel(n_vars=4, d_model=8, n_heads=2, dropout=0.0, d_emb=16, text_window=3, d_att_text=8)
    info = load_checkpoint(fresh, UncertaintyWeightedHuber(), ckpt, "cpu")
    assert info["epoch"] in (0, 1)
    np.testing.assert_allclose(predict(fresh, val_loader, "cpu")["pred"], out["pred"], atol=1e-6)
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_trainer.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.models.trainer'`

- [ ] **Step 3: Escribir `src/models/trainer.py`**

```python
"""Bucle de entrenamiento por pliegue (Sección 11 de la spec).

AdamW, coseno con warmup por paso, AMP solo en CUDA, recorte de gradiente,
early stopping sobre la media de Huber de validación de ambos horizontes y
checkpoint del mejor estado (modelo + parámetros de la pérdida).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import metrics_by_horizon
from src.features.targets import TargetScaler

LogFn = Callable[[str, float, int], None]
INPUT_KEYS = ("x_num", "text_emb", "text_mask", "text_known")


def _device_type(device: str) -> str:
    return "cuda" if str(device).startswith("cuda") else "cpu"


def move_batch(batch: dict, device: str) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(model: nn.Module, criterion: nn.Module, loader: DataLoader, optimizer, scheduler, grad_scaler, device: str, grad_clip: float, use_amp: bool) -> dict[str, float]:
    model.train()
    criterion.train()
    sums = {"loss_total": 0.0, "huber_h1": 0.0, "huber_h65": 0.0, "gate_mean": 0.0}
    n_batches = 0
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=_device_type(device), dtype=torch.float16, enabled=use_amp):
            out = model(*(batch[k] for k in INPUT_KEYS))
        loss, task = criterion(out["pred"].float(), batch["y"], batch["is_synthetic"])
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(criterion.parameters()), grad_clip)
        grad_scaler.step(optimizer)
        grad_scaler.update()
        scheduler.step()
        sums["loss_total"] += float(loss.item())
        sums["huber_h1"] += float(task[0].item())
        sums["huber_h65"] += float(task[1].item())
        sums["gate_mean"] += float(out["gate_mean"].item())
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in sums.items()}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str, use_amp: bool = False) -> dict[str, np.ndarray]:
    model.eval()
    preds, ys, gates, vsn_sum, n_total = [], [], [], None, 0
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=_device_type(device), dtype=torch.float16, enabled=use_amp):
            out = model(*(batch[k] for k in INPUT_KEYS))
        preds.append(out["pred"].float().cpu().numpy())
        ys.append(batch["y"].float().cpu().numpy())
        gates.append(out["gate_sample"].float().cpu().numpy())
        batch_vsn = out["vsn_weights"].float().mean(dim=1).sum(dim=0).cpu().numpy()
        vsn_sum = batch_vsn if vsn_sum is None else vsn_sum + batch_vsn
        n_total += len(batch["y"])
    return {
        "pred": np.concatenate(preds), "y": np.concatenate(ys), "gate": np.concatenate(gates),
        "vsn": vsn_sum / max(n_total, 1),
    }


def huber_per_task(pred: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
    return F.huber_loss(torch.as_tensor(pred), torch.as_tensor(y), reduction="none", delta=delta).mean(dim=0).numpy()


def save_checkpoint(model: nn.Module, criterion: nn.Module, path: Path, epoch: int, score: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "criterion": criterion.state_dict(), "epoch": int(epoch), "val_score": float(score)}, path)


def load_checkpoint(model: nn.Module, criterion: nn.Module, path: Path, device: str) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    criterion.load_state_dict(ckpt["criterion"])
    model.to(device)
    criterion.to(device)
    return {"epoch": ckpt["epoch"], "val_score": ckpt["val_score"]}


def train_one_fold(model, criterion, train_loader, val_loader, sampler, cfg_train, device: str, ckpt_path: Path, log_metric: LogFn, target_scaler: TargetScaler) -> list[dict]:
    model.to(device)
    criterion.to(device)
    params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg_train.lr, weight_decay=cfg_train.weight_decay)
    steps_per_epoch = max(len(train_loader), 1)
    scheduler = make_scheduler(optimizer, cfg_train.max_epochs * steps_per_epoch, cfg_train.warmup_epochs * steps_per_epoch)
    use_amp = bool(cfg_train.amp) and _device_type(device) == "cuda"
    grad_scaler = torch.amp.GradScaler(_device_type(device), enabled=use_amp)
    delta = float(getattr(criterion, "delta", 1.0))

    best, bad, history = float("inf"), 0, []
    for epoch in range(cfg_train.max_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_stats = train_epoch(model, criterion, train_loader, optimizer, scheduler, grad_scaler, device, cfg_train.grad_clip, use_amp)
        val = predict(model, val_loader, device, use_amp)
        val_huber = huber_per_task(val["pred"], val["y"], delta)
        val_metrics = metrics_by_horizon(target_scaler.inverse(val["y"]), target_scaler.inverse(val["pred"]))
        score = float(val_huber.mean())
        record = {
            "epoch": epoch,
            **{f"train/{k}": v for k, v in train_stats.items()},
            "val/huber_h1": float(val_huber[0]), "val/huber_h65": float(val_huber[1]),
            **{f"val/{k}": v for k, v in val_metrics.items()},
            "val/score": score,
            "text_gate_mean": train_stats["gate_mean"],
            "uw_s_h1": float(criterion.log_vars[0].item()), "uw_s_h65": float(criterion.log_vars[1].item()),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        for name, value in record.items():
            if name != "epoch" and np.isfinite(value):
                log_metric(name, float(value), epoch)
        history.append(record)
        if score < best:
            best, bad = score, 0
            save_checkpoint(model, criterion, ckpt_path, epoch, score)
        else:
            bad += 1
            if bad >= cfg_train.patience:
                break
    load_checkpoint(model, criterion, ckpt_path, device)
    return history
```

- [ ] **Step 4: Ejecutar y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_trainer.py -v`
Expected: 1 PASSED

- [ ] **Step 5: Commit**

```bash
git add src/models/trainer.py tests/test_trainer.py
git commit -m "feat(models): bucle de entrenamiento con AdamW, coseno, AMP, early stopping y checkpoint

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 24: Entrypoint `train.py` con el Run de MLflow y smoke end-to-end

**Files:**
- Create: `src/train.py`
- Test: `tests/test_train_smoke.py`

**Interfaces:**
- Consumes: todo lo anterior.
- Produces: `main(argv: list[str] | None = None) -> str` (run_id del run padre); `load_bundle(cfg) -> DataBundle`; `resolve_ffd(log_close, train_end, cfg, paths) -> dict`; `build_synthetic_bank(k, fold, fold_data, frame, cfg, paths, mean_cls, device) -> SyntheticBank | None`; `run_fold(k, fold, frame, cfg, paths, art_idx, art_known, emb, mean_cls, device) -> dict` con `metrics` y `oos`; `run_backtests(oos, cfg, horizon) -> None`.

- [ ] **Step 1: Escribir el test smoke**

`tests/test_train_smoke.py`:
```python
"""Smoke end-to-end: train.py con configs/smoke.yaml crea un run de MLflow completo en CPU."""
import mlflow

from src.train import main


def test_train_smoke_end_to_end(tmp_path):
    root = tmp_path / "data"
    tracking = (tmp_path / "mlruns").as_posix()
    run_id = main(["--config", "configs/smoke.yaml", f"data.root={root.as_posix()}", f"mlflow.tracking_uri={tracking}"])

    client = mlflow.MlflowClient(tracking_uri=tracking)
    run = client.get_run(run_id)
    metrics = run.data.metrics
    for key in ("cv/mean_ic_h1", "cv/mean_ic_h65", "cv/mean_mae_h1", "cv/std_mae_h65", "bt/sharpe_h1", "bt/sharpe_h65", "bt/bh_sharpe_h1"):
        assert key in metrics, key
    assert "ffd_d" in run.data.params and run.data.params["bar_label"] == "synthetic"

    children = client.search_runs([run.info.experiment_id], f"tags.mlflow.parentRunId = '{run_id}'")
    assert len(children) == 2
    child_metrics = children[0].data.metrics
    for key in ("val/huber_h1", "val/huber_h65", "test/ic_h1", "test/ic_h65", "text_gate_mean", "uw_s_h1", "uw_s_h65", "gan/disc_score", "test/text_gate_mean"):
        assert key in child_metrics, key

    for k in (0, 1):
        assert (root / "artifacts" / f"fold{k}" / "model_best.pt").exists()
        assert (root / "artifacts" / f"fold{k}" / "timegan.pt").exists()
        assert (root / "artifacts" / f"fold{k}" / "mrmr_features.json").exists()
    assert (root / "artifacts" / "oos_predictions.parquet").exists()
    assert (root / "artifacts" / "ffd.json").exists()
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_train_smoke.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'src.train'`

- [ ] **Step 3: Escribir `src/train.py`**

```python
"""Entrypoint de entrenamiento con MLflow (Sección 11 de la spec).

Uso:
  python -m src.train --config configs/colab.yaml            # datos reales en Drive
  python -m src.train --config configs/smoke.yaml            # sintético, CPU, < 1 minuto
  python -m src.train --config configs/colab.yaml gan.enabled=false   # ablación sin inyección

Flujo: run padre -> bundle -> features -> pliegues purgados -> d de FFD sobre
el entrenamiento del pliegue 1 -> por pliegue (run anidado): scalers, mRMR,
GAN + banco de shocks, entrenamiento híbrido, evaluación en test -> agregación,
backtest y figuras en el run padre.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.backtesting.engine import run_backtest
from src.backtesting.strategy import overlapping_exposure, threshold_signal
from src.config import Config, DataPaths, data_paths, load_config
from src.data.synthetic import DataBundle, load_real_bundle, make_synthetic_bundle
from src.evaluation.metrics import metrics_by_horizon
from src.evaluation.purged_cv import FoldSplit, first_index_at_or_after, purged_walk_forward
from src.features.dataset import HybridDataset, MixedBatchSampler, SyntheticBank, build_article_index, compute_candle_mean_cls
from src.features.fracdiff import search_min_d
from src.features.pipeline import FeatureFrame, FoldData, build_feature_frame, prepare_fold
from src.models.hybrid import build_model, count_parameters
from src.models.losses import UncertaintyWeightedHuber
from src.models.timegan import (
    GanConfig, TimeGAN, build_conditions, build_gan_sequences, discriminative_score, sample_sequences,
    targets_from_sequences, train_timegan, vol_bin_edges, vol_bins,
)
from src.models.trainer import load_checkpoint, predict, train_one_fold
from src.visualization import plots
from src.visualization.mlflow_utils import log_dataframe, log_figure, log_json, log_params_safe

log = logging.getLogger("train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mlflow_metric(name: str, value: float, step: int) -> None:
    mlflow.log_metric(name, float(value), step=step)


def load_bundle(cfg: Config) -> DataBundle:
    if cfg.data.synthetic:
        return make_synthetic_bundle(cfg.data.synthetic_n_bars, cfg.data.synthetic_n_articles, cfg.data.synthetic_start, seed=cfg.train.seed, d_emb=cfg.model.d_emb)
    return load_real_bundle(data_paths(cfg))


def resolve_ffd(log_close: np.ndarray, train_end: int, cfg: Config, paths: DataPaths) -> dict:
    """d de FFD estimado una sola vez sobre el entrenamiento del pliegue 1 y cacheado en artifacts/ffd.json."""
    if paths.ffd_json.exists():
        return json.loads(paths.ffd_json.read_text(encoding="utf-8"))
    result = search_min_d(log_close[:train_end], d_step=cfg.features.ffd_d_step, tau=cfg.features.ffd_tau, pvalue_threshold=cfg.features.ffd_pvalue)
    info = {"d": result.d, "pvalue": result.pvalue, "corr": result.corr, "table": result.table.to_dict(orient="list"), "train_end": int(train_end)}
    paths.ffd_json.parent.mkdir(parents=True, exist_ok=True)
    paths.ffd_json.write_text(json.dumps(info), encoding="utf-8")
    return info


def build_synthetic_bank(k: int, fold: FoldSplit, fold_data: FoldData, frame: FeatureFrame, cfg: Config, paths: DataPaths, mean_cls: np.ndarray, device: str) -> SyntheticBank | None:
    L, H = cfg.cv.lookback, cfg.cv.horizon_long
    anchors = fold_data.train_pos[fold_data.train_pos + H < fold.train_end]
    if len(anchors) < 8:
        log.warning("Pliegue %d: anclas insuficientes para el GAN (%d); sin inyección", k, len(anchors))
        return None
    rng = np.random.default_rng(cfg.train.seed + k)
    if len(anchors) > cfg.gan.max_train_sequences:
        anchors = np.sort(rng.choice(anchors, cfg.gan.max_train_sequences, replace=False))
    X = build_gan_sequences(fold_data.x_scaled, anchors, L, H)
    ok = ~np.isnan(X).any(axis=(1, 2))
    X, anchors = X[ok], anchors[ok]

    vol_all = frame.features["rvol_65"].to_numpy(dtype=float)
    edges = vol_bin_edges(vol_all[anchors], cfg.gan.n_vol_bins)
    bins = vol_bins(vol_all, edges)
    C = build_conditions(mean_cls, anchors, bins, cfg.gan.n_vol_bins)

    model = TimeGAN(n_features=X.shape[2], d_emb=cfg.model.d_emb, n_vol_bins=cfg.gan.n_vol_bins, d_cond_proj=cfg.gan.d_cond_proj, d_z=cfg.gan.d_z, hidden=cfg.gan.hidden, d_noise=cfg.gan.d_noise)
    ckpt = paths.fold_dir(k) / "timegan.pt"
    if ckpt.exists() and cfg.gan.resume:
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.to(device)
        mlflow.set_tag("gan_resumed", "true")
    else:
        train_timegan(model, X, C, GanConfig.from_config(cfg.gan), device=device, log_fn=_mlflow_metric, seed=cfg.train.seed + k)
        torch.save(model.state_dict(), ckpt)

    shock = anchors[bins[anchors] == cfg.gan.shock_bin]
    if len(shock) == 0:
        shock = anchors
    chosen = rng.choice(shock, cfg.gan.n_synthetic, replace=True)
    C_shock = build_conditions(mean_cls, chosen, bins, cfg.gan.n_vol_bins, force_bin=cfg.gan.shock_bin)
    seq = sample_sequences(model, C_shock, L + H, device=device, seed=cfg.train.seed + k)
    y_raw = targets_from_sequences(seq, fold_data.ret_col, fold_data.ret_mean, fold_data.ret_std, L, H)
    y_std = fold_data.target_scaler.transform(y_raw).astype(np.float32)

    n_eval = min(len(X), len(seq), 512)
    disc = discriminative_score(X[:n_eval], seq[:n_eval], epochs=cfg.gan.disc_epochs, device=device)
    mlflow.log_metric("gan/disc_score", disc)
    mlflow.log_metric("gan/n_train_sequences", float(len(X)))
    log_figure(plots.plot_gan_pca(X[:n_eval], seq[:n_eval]), "figures/gan_pca.png")
    log_figure(plots.plot_gan_paths(X, seq, fold_data.ret_col), "figures/gan_paths.png")
    return SyntheticBank(x_num=seq[:, :L].astype(np.float32), y=y_std, anchor_pos=chosen.astype(np.int64))


def run_fold(k: int, fold: FoldSplit, frame: FeatureFrame, cfg: Config, paths: DataPaths, art_idx, art_known, emb, mean_cls, device: str) -> dict:
    fold_dir = paths.fold_dir(k)
    fold_dir.mkdir(parents=True, exist_ok=True)
    fold_data = prepare_fold(frame, fold, cfg)
    ts = frame.grid["ts_close"]
    log_params_safe({
        "fold": k,
        "train_start": ts.iloc[fold_data.train_pos[0]], "train_end": ts.iloc[fold_data.train_pos[-1]],
        "val_start": ts.iloc[fold_data.val_pos[0]], "val_end": ts.iloc[fold_data.val_pos[-1]],
        "test_start": ts.iloc[fold_data.test_pos[0]], "test_end": ts.iloc[fold_data.test_pos[-1]],
        "n_train": len(fold_data.train_pos), "n_val": len(fold_data.val_pos), "n_test": len(fold_data.test_pos),
        "n_features": len(fold_data.feature_names), "features": ",".join(fold_data.feature_names),
    })
    (fold_dir / "mrmr_features.json").write_text(json.dumps(fold_data.feature_names), encoding="utf-8")
    fold_data.target_scaler.save(fold_dir / "target_scaler.json")
    with open(fold_dir / "feature_scaler.pkl", "wb") as fh:
        pickle.dump(fold_data.feature_scaler, fh)

    bank = build_synthetic_bank(k, fold, fold_data, frame, cfg, paths, mean_cls, device) if cfg.gan.enabled else None
    L, M = cfg.cv.lookback, cfg.news.text_window

    def make_dataset(positions, synthetic=None):
        return HybridDataset(fold_data.x_scaled, fold_data.y_std, positions, art_idx, art_known, emb, L, M, synthetic=synthetic)

    n_syn = 0 if bank is None else len(bank.y)
    sampler = MixedBatchSampler(len(fold_data.train_pos), n_syn, cfg.train.batch_size, cfg.gan.rho, seed=cfg.train.seed + k)
    workers = int(cfg.train.num_workers)
    pin = device.startswith("cuda")
    train_loader = DataLoader(make_dataset(fold_data.train_pos, bank), batch_sampler=sampler, num_workers=workers, pin_memory=pin)
    val_loader = DataLoader(make_dataset(fold_data.val_pos), batch_size=cfg.train.batch_size * 2, shuffle=False, num_workers=workers, pin_memory=pin)
    test_loader = DataLoader(make_dataset(fold_data.test_pos), batch_size=cfg.train.batch_size * 2, shuffle=False, num_workers=workers, pin_memory=pin)

    model = build_model(cfg, n_vars=len(fold_data.feature_names)).to(device)
    criterion = UncertaintyWeightedHuber(2, tuple(cfg.loss.base_weights), cfg.loss.delta, cfg.loss.lambda_syn).to(device)
    mlflow.log_param("n_parameters", count_parameters(model))
    ckpt = fold_dir / "model_best.pt"
    if ckpt.exists() and cfg.train.resume:
        info = load_checkpoint(model, criterion, ckpt, device)
        mlflow.set_tag("resumed", "true")
        log.info("Pliegue %d: checkpoint reanudado (época %d, val %.4f)", k, info["epoch"], info["val_score"])
    else:
        train_one_fold(model, criterion, train_loader, val_loader, sampler, cfg.train, device, ckpt, _mlflow_metric, fold_data.target_scaler)

    use_amp = bool(cfg.train.amp) and device.startswith("cuda")
    test = predict(model, test_loader, device, use_amp)
    y_raw = fold_data.target_scaler.inverse(test["y"])
    pred_raw = fold_data.target_scaler.inverse(test["pred"])
    metrics = metrics_by_horizon(y_raw, pred_raw)
    for name, value in metrics.items():
        if np.isfinite(value):
            mlflow.log_metric(f"test/{name}", float(value))
    mlflow.log_metric("test/text_gate_mean", float(test["gate"].mean()))

    oos = pd.DataFrame({
        "fold": k,
        "ts_close": ts.iloc[fold_data.test_pos].reset_index(drop=True),
        "y1": y_raw[:, 0], "y65": y_raw[:, 1], "pred_h1": pred_raw[:, 0], "pred_h65": pred_raw[:, 1],
        "gate": test["gate"],
        "sigma_h1": float(fold_data.target_scaler.std[0]), "sigma_h65": float(fold_data.target_scaler.std[1]),
    })
    oos.to_parquet(fold_dir / "oos_predictions.parquet", index=False)
    log_figure(plots.plot_vsn_importance(fold_data.feature_names, test["vsn"]), "figures/vsn_importance.png")
    log_figure(plots.plot_gate_over_time(test["gate"], f"compuerta de texto en test, pliegue {k}"), "figures/gate_test.png")
    for j, h in enumerate(("h1", "h65")):
        log_figure(plots.plot_pred_vs_real(y_raw[:, j], pred_raw[:, j], f"{h}, pliegue {k}"), f"figures/pred_vs_real_{h}.png")
    mlflow.log_artifacts(str(fold_dir), artifact_path="fold_artifacts")
    return {"metrics": metrics, "oos": oos}


def run_backtests(oos: pd.DataFrame, cfg: Config, horizon: int) -> None:
    ret_next = oos["y1"].to_numpy(dtype=float)
    tau, cost, bpy = cfg.backtest.tau, cfg.backtest.cost_bps, cfg.backtest.bars_per_year
    pos_h1 = threshold_signal((oos["pred_h1"] / oos["sigma_h1"]).to_numpy(), 1.0, tau)
    signal_h65 = threshold_signal((oos["pred_h65"] / oos["sigma_h65"]).to_numpy(), 1.0, tau)
    pos_h65 = overlapping_exposure(signal_h65, horizon)
    bh = np.exp(np.cumsum(ret_next))
    for name, position in (("h1", pos_h1), ("h65", pos_h65)):
        result = run_backtest(ret_next, position, cost_bps=cost, bars_per_year=bpy)
        for metric, value in result.metrics.items():
            if np.isfinite(value):
                mlflow.log_metric(f"bt/{metric}_{name}", float(value))
        log_figure(plots.plot_equity(result.equity, bh, f"estrategia {name} vs comprar y mantener"), f"figures/equity_{name}.png")


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Entrena el sistema híbrido con validación purgada y MLflow")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*", help="clave=valor, p. ej. gan.enabled=false")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    paths = data_paths(cfg)
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    set_seed(cfg.train.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=cfg.mlflow.run_name) as parent:
        log_params_safe(cfg.to_flat_dict())
        mlflow.set_tag("device", device)
        bundle = load_bundle(cfg)
        mlflow.log_param("bar_label", bundle.bar_label)

        frame0 = build_feature_frame(bundle, cfg, ffd_d=None)
        n_bars, H = len(frame0.features), cfg.cv.horizon_long
        test_start = first_index_at_or_after(frame0.grid["ts_close"], cfg.cv.test_start)
        folds = purged_walk_forward(n_bars, test_start, cfg.cv.n_folds, H, cfg.cv.val_frac)

        ffd = resolve_ffd(frame0.log_close, folds[0].train_end, cfg, paths)
        mlflow.log_params({"ffd_d": ffd["d"], "ffd_adf_pvalue": ffd["pvalue"], "ffd_corr_with_original": ffd["corr"]})
        log_figure(plots.plot_ffd_search(pd.DataFrame(ffd["table"]), ffd["d"], cfg.features.ffd_pvalue), "figures/ffd_search.png")
        frame = build_feature_frame(bundle, cfg, ffd_d=ffd["d"])

        art_idx, art_known = build_article_index(bundle.aligned, frame.grid["ts_close"], cfg.news.k_in, cfg.news.k_off)
        mean_cls_path = paths.features_dir / "candle_mean_cls.npy"
        if mean_cls_path.exists() and not cfg.data.synthetic:
            mean_cls = np.load(mean_cls_path)
        else:
            mean_cls = compute_candle_mean_cls(art_idx, bundle.emb)
            if not cfg.data.synthetic:
                mean_cls_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(mean_cls_path, mean_cls)

        fold_results = []
        for fold in folds:
            with mlflow.start_run(run_name=f"fold_{fold.fold}", nested=True):
                fold_results.append(run_fold(fold.fold, fold, frame, cfg, paths, art_idx, art_known, bundle.emb, mean_cls, device))

        for name in fold_results[0]["metrics"]:
            values = np.array([r["metrics"][name] for r in fold_results], dtype=float)
            if np.isfinite(values).any():
                mlflow.log_metric(f"cv/mean_{name}", float(np.nanmean(values)))
                mlflow.log_metric(f"cv/std_{name}", float(np.nanstd(values)))
        oos = pd.concat([r["oos"] for r in fold_results], ignore_index=True).sort_values("ts_close").reset_index(drop=True)
        oos.to_parquet(paths.artifacts_dir / "oos_predictions.parquet", index=False)
        log_dataframe(oos, "oos_predictions.csv")
        run_backtests(oos, cfg, H)
        log_json([{"fold": f.fold, "train_end": f.train_end, "test_start": int(f.test_idx[0]), "test_end": int(f.test_idx[-1])} for f in folds], "folds.json")
        log.info("Run %s completado", parent.info.run_id)
        return parent.info.run_id


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Ejecutar el smoke y verificar que pasa**

Run: `.venv/Scripts/python.exe -m pytest tests/test_train_smoke.py -v -s`
Expected: 1 PASSED en menos de dos minutos. Si algún nombre de métrica faltara, revisar el mapeo de nombres entre `trainer.py` y este test antes de tocar el modelo.

- [ ] **Step 5: Ejecutar el smoke por CLI y la suite completa**

Run: `.venv/Scripts/python.exe -m src.train --config configs/smoke.yaml && .venv/Scripts/python.exe -m pytest -q`
Expected: log `Run <id> completado`; `data/smoke/mlruns/` creado; suite completa PASSED.

- [ ] **Step 6: Commit**

```bash
git add src/train.py tests/test_train_smoke.py
git commit -m "feat: entrypoint de entrenamiento con run de MLflow, CV purgada, GAN por pliegue, evaluación y backtest

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Fase 8: Notebooks y README

### Task 25: Notebooks de exploración y validación para Colab

**Files:**
- Create: `notebooks/build_notebooks.py`
- Create (generados por el script): `notebooks/exploration.ipynb`, `notebooks/validation.ipynb`
- Test: `tests/test_notebooks.py`

**Interfaces:**
- Produces: `build_exploration() -> nbformat.NotebookNode`; `build_validation() -> nbformat.NotebookNode`; `main()` escribe ambos `.ipynb` junto al script. Ambos notebooks empiezan con la misma celda de setup de Colab.

- [ ] **Step 1: Escribir el test**

`tests/test_notebooks.py`:
```python
"""Los notebooks se generan con nbformat, validan y contienen las secciones exigidas por la spec."""
import nbformat

from notebooks.build_notebooks import build_exploration, build_validation


def _sources(nb):
    return "\n".join(cell.source for cell in nb.cells)


def test_exploration_notebook_is_valid_and_complete():
    nb = build_exploration()
    nbformat.validate(nb)
    src = _sources(nb)
    for needle in ("drive.mount", "pip install -r requirements.txt", "search_min_d", "mrmr_select", "segment", "time_known", "imputed"):
        assert needle in src, needle


def test_validation_notebook_is_valid_and_complete():
    nb = build_validation()
    nbformat.validate(nb)
    src = _sources(nb)
    for needle in ("mlflow.search_runs", "parentRunId", "oos_predictions", "run_backtest", "gate", "gan_pca"):
        assert needle in src, needle
```

- [ ] **Step 2: Ejecutar y verificar que falla**

Run: `.venv/Scripts/python.exe -m pytest tests/test_notebooks.py -v`
Expected: FAIL con `ModuleNotFoundError: No module named 'notebooks'`

- [ ] **Step 3: Escribir `notebooks/__init__.py` (vacío) y `notebooks/build_notebooks.py`**

`notebooks/__init__.py`:
```python
"""Notebooks de Colab generados por build_notebooks.py."""
```

`notebooks/build_notebooks.py`:
```python
"""Genera exploration.ipynb y validation.ipynb con nbformat.

Se generan por código para que su contenido esté versionado como texto legible
y sea reproducible. Ejecutar: python notebooks/build_notebooks.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

SETUP_MD = """## Setup de Colab

Monta Drive, instala dependencias y clona el repositorio. Si trabajas sin GitHub,
copia el repo a `MyDrive/qqq_hybrid/repo` y ajusta `REPO_DIR`.
La key de Alpha Vantage se lee de los secretos de Colab (icono de la llave)."""

SETUP_CODE = '''import os, sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/TU_USUARIO/qqq_hybrid.git"  # cámbialo por tu repo
REPO_DIR = Path("/content/qqq_hybrid")

if IN_COLAB:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    if not REPO_DIR.exists():
        os.system(f"git clone {REPO_URL} {REPO_DIR}")
    os.chdir(REPO_DIR)
    os.system("pip install -q -r requirements.txt")
    try:
        os.environ["ALPHAVANTAGE_API_KEY"] = userdata.get("ALPHAVANTAGE_API_KEY")
    except Exception:
        print("Sin secreto ALPHAVANTAGE_API_KEY: la descarga de precios no funcionará en esta sesión")
    CONFIG = "configs/colab.yaml"
else:
    os.chdir(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())
    CONFIG = "configs/smoke.yaml"  # local: datos sintéticos

sys.path.insert(0, str(Path.cwd()))
print("Directorio:", Path.cwd(), "| config:", CONFIG)'''

EXPLORATION_CELLS = [
    new_markdown_cell("# Exploración: velas, noticias, FFD y mRMR\n\nCobertura de la rejilla RTH, distribución de noticias dentro y fuera de horario, curva de diferenciación fraccional y ranking mRMR sobre el primer pliegue."),
    new_markdown_cell(SETUP_MD),
    new_code_cell(SETUP_CODE),
    new_code_cell('''import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.config import load_config, data_paths
from src.train import load_bundle
from src.features.pipeline import build_feature_frame
from src.evaluation.purged_cv import first_index_at_or_after, purged_walk_forward
from src.features.fracdiff import search_min_d
from src.features.mrmr import mrmr_select
from src.visualization import plots

cfg = load_config(CONFIG)
paths = data_paths(cfg)
bundle = load_bundle(cfg)
frame = build_feature_frame(bundle, cfg)
print(f"{len(frame.features)} velas | {len(bundle.aligned)} artículos alineados | etiqueta de vela: {bundle.bar_label}")'''),
    new_markdown_cell("## Cobertura de velas por año y velas imputadas"),
    new_code_cell('''ohlcv = bundle.ohlcv
year = pd.to_datetime(ohlcv["session_date"]).dt.year
coverage = ohlcv.groupby(year).agg(velas=("close", "size"), imputadas=("imputed", "sum"))
coverage["imputadas_pct"] = 100 * coverage["imputadas"] / coverage["velas"]
display(coverage)
coverage["velas"].plot(kind="bar", title="velas por año"); plt.show()'''),
    new_markdown_cell("## Noticias por vela: en horario vs fuera de horario\n\nEl segmento `off` agrupa premercado, post-cierre, fines de semana, festivos y filas con fecha sin hora (`time_known = 0`)."),
    new_code_cell('''aligned = bundle.aligned
per_bar = aligned.groupby(["ts_close", "segment"]).size().unstack("segment").fillna(0)
print("Artículos por segmento:", aligned["segment"].value_counts().to_dict())
print("Fracción con hora conocida:", round(float(aligned["time_known"].mean()), 3))
display(per_bar.describe())
hour_et = aligned["ts_utc"].dt.tz_convert("America/New_York").dt.hour
hour_et[aligned["time_known"] == 1].value_counts().sort_index().plot(kind="bar", title="hora ET de publicación (hora conocida)"); plt.show()
if not cfg.data.synthetic:
    news = pd.read_parquet(paths.news_ndx, columns=["article_id", "publisher"])
    merged = aligned.merge(news, on="article_id")
    display(merged.groupby("publisher")["time_known"].agg(["size", "mean"]).sort_values("size", ascending=False).head(15))'''),
    new_markdown_cell("## Diferenciación fraccional: curva de d contra p-valor ADF y correlación\n\nSe estima sobre el tramo de entrenamiento del pliegue 1 para evitar fuga."),
    new_code_cell('''test_start = first_index_at_or_after(frame.grid["ts_close"], cfg.cv.test_start)
folds = purged_walk_forward(len(frame.features), test_start, cfg.cv.n_folds, cfg.cv.horizon_long, cfg.cv.val_frac)
result = search_min_d(frame.log_close[: folds[0].train_end], d_step=cfg.features.ffd_d_step, tau=cfg.features.ffd_tau, pvalue_threshold=cfg.features.ffd_pvalue)
print(f"d = {result.d:.2f} | p-valor ADF = {result.pvalue:.4f} | corr con la serie original = {result.corr:.3f}")
display(result.table)
plots.plot_ffd_search(result.table, result.d, cfg.features.ffd_pvalue); plt.show()'''),
    new_markdown_cell("## Ranking mRMR sobre el pliegue 1"),
    new_code_cell('''from src.features.pipeline import prepare_fold
frame_ffd = build_feature_frame(bundle, cfg, ffd_d=result.d)
fold0 = prepare_fold(frame_ffd, folds[0], cfg)
print("Seleccionadas:", fold0.feature_names)
ranking = mrmr_select(pd.DataFrame(fold0.feature_scaler.transform(frame_ffd.features.to_numpy(float)), columns=frame_ffd.features.columns).iloc[fold0.train_pos],
                      frame_ffd.targets.iloc[fold0.train_pos].to_numpy(float), k=len(frame_ffd.features.columns))
display(pd.DataFrame({"orden": range(1, len(ranking) + 1), "feature": ranking}))'''),
    new_markdown_cell("## Ejemplo de alineación\n\nCinco artículos con su vela asignada. La vela siempre cierra después de la publicación."),
    new_code_cell('''sample = aligned.sample(5, random_state=0).copy()
sample["ts_et"] = sample["ts_utc"].dt.tz_convert("America/New_York")
display(sample[["article_id", "ts_et", "ts_close", "segment", "time_known"]])
assert (aligned["ts_utc"] < aligned["ts_close"]).all()'''),
]

VALIDATION_CELLS = [
    new_markdown_cell("# Validación: resultados de MLflow, predicciones fuera de muestra, backtest y GAN"),
    new_markdown_cell(SETUP_MD),
    new_code_cell(SETUP_CODE),
    new_code_cell('''import numpy as np, pandas as pd, matplotlib.pyplot as plt, mlflow
from IPython.display import Image, display
from src.config import load_config, data_paths
from src.backtesting.engine import run_backtest
from src.backtesting.strategy import overlapping_exposure, threshold_signal
from src.visualization import plots

cfg = load_config(CONFIG)
paths = data_paths(cfg)
mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
experiment = mlflow.get_experiment_by_name(cfg.mlflow.experiment)
runs = mlflow.search_runs([experiment.experiment_id], order_by=["start_time DESC"])
parents = runs[runs["tags.mlflow.parentRunId"].isna()] if "tags.mlflow.parentRunId" in runs.columns else runs  # sin padre = run padre
display(parents[[c for c in parents.columns if c.startswith(("run_id", "start_time", "metrics.cv/mean_ic", "metrics.bt/sharpe"))]].head(10))
PARENT_RUN_ID = parents["run_id"].iloc[0]
print("Run padre seleccionado:", PARENT_RUN_ID)'''),
    new_markdown_cell("## Métricas por pliegue y horizonte"),
    new_code_cell('''children = mlflow.search_runs([experiment.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{PARENT_RUN_ID}'", order_by=["params.fold ASC"])
cols = ["params.fold"] + [c for c in children.columns if c.startswith("metrics.test/")]
table = children[cols].set_index("params.fold")
table.columns = [c.replace("metrics.test/", "") for c in table.columns]
display(table.T)
parent = mlflow.get_run(PARENT_RUN_ID)
summary = {k: v for k, v in parent.data.metrics.items() if k.startswith("cv/")}
display(pd.Series(summary).sort_index().to_frame("valor"))'''),
    new_markdown_cell("## Predicción contra real fuera de muestra"),
    new_code_cell('''oos = pd.read_parquet(paths.artifacts_dir / "oos_predictions.parquet")
for h in ("h1", "h65"):
    y_col = "y1" if h == "h1" else "y65"
    plots.plot_pred_vs_real(oos[y_col], oos[f"pred_{h}"], f"{h} fuera de muestra"); plt.show()
    print(h, "IC Spearman:", round(oos[[y_col, f"pred_{h}"]].corr(method="spearman").iloc[0, 1], 4))'''),
    new_markdown_cell("## Backtest sobre las predicciones concatenadas"),
    new_code_cell('''ret_next = oos["y1"].to_numpy()
bh = np.exp(np.cumsum(ret_next))
pos_h1 = threshold_signal((oos["pred_h1"] / oos["sigma_h1"]).to_numpy(), 1.0, cfg.backtest.tau)
pos_h65 = overlapping_exposure(threshold_signal((oos["pred_h65"] / oos["sigma_h65"]).to_numpy(), 1.0, cfg.backtest.tau), cfg.cv.horizon_long)
for name, pos in (("h1", pos_h1), ("h65", pos_h65)):
    res = run_backtest(ret_next, pos, cfg.backtest.cost_bps, cfg.backtest.bars_per_year)
    display(pd.Series(res.metrics, name=name).to_frame())
    plots.plot_equity(res.equity, bh, f"estrategia {name} vs comprar y mantener"); plt.show()'''),
    new_markdown_cell("## Compuerta de texto a lo largo del tiempo\n\nValores cercanos a 0 indican que el modelo cierra la vía semántica (ruido mediático)."),
    new_code_cell('''plt.figure(figsize=(10, 3)); plt.plot(oos["ts_close"], oos["gate"], linewidth=0.6); plt.ylim(0, 1); plt.title("gate medio por muestra"); plt.show()
display(oos.groupby("fold")["gate"].describe())'''),
    new_markdown_cell("## Calidad del GAN por pliegue\n\nScore discriminativo cercano a 0.5 es mejor. Figuras PCA y trayectorias registradas en cada run anidado."),
    new_code_cell('''client = mlflow.MlflowClient()
for _, row in children.iterrows():
    print("fold", row["params.fold"], "| disc_score:", round(row.get("metrics.gan/disc_score", float("nan")), 3))
    for fig_name in ("figures/gan_pca.png", "figures/gan_paths.png", "figures/vsn_importance.png"):
        try:
            display(Image(filename=client.download_artifacts(row["run_id"], fig_name)))
        except Exception as exc:
            print("  sin", fig_name, "->", exc)'''),
]


def build_exploration() -> nbformat.NotebookNode:
    nb = new_notebook(cells=EXPLORATION_CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
    return nb


def build_validation() -> nbformat.NotebookNode:
    nb = new_notebook(cells=VALIDATION_CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
    return nb


def main() -> None:
    here = Path(__file__).parent
    nbformat.write(build_exploration(), here / "exploration.ipynb")
    nbformat.write(build_validation(), here / "validation.ipynb")
    print("Notebooks escritos en", here)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Generar los notebooks, ejecutar el test y verificar que pasa**

Run: `.venv/Scripts/python.exe notebooks/build_notebooks.py && .venv/Scripts/python.exe -m pytest tests/test_notebooks.py -v`
Expected: `Notebooks escritos en ...notebooks`; 2 PASSED

- [ ] **Step 5: Commit**

```bash
git add notebooks/__init__.py notebooks/build_notebooks.py notebooks/exploration.ipynb notebooks/validation.ipynb tests/test_notebooks.py
git commit -m "feat(notebooks): exploration y validation generados con nbformat y celda de setup de Colab

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

### Task 26: README con runbook de Colab y verificación final

**Files:**
- Modify: `README.md` (reemplazar el contenido inicial)

- [ ] **Step 1: Escribir `README.md`**

```markdown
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

1. Sube el repositorio a GitHub (o copia la carpeta a `MyDrive/qqq_hybrid/repo`).
2. En Colab, guarda tu key en Secretos como `ALPHAVANTAGE_API_KEY`. `TIME_SERIES_INTRADAY`
   con histórico mensual requiere un plan Premium de Alpha Vantage; con key gratuita el
   descargador se detiene e informa `premium_endpoint`.
3. Ejecuta la celda de setup de cualquiera de los notebooks (monta Drive, clona, instala).
4. Lanza las etapas en orden desde una celda con `!`:

| Paso | Comando | Salida en `MyDrive/qqq_hybrid/` | Tiempo estimado |
|---|---|---|---|
| Precios | `python -m src.data.alphavantage --config configs/colab.yaml` | `raw/qqq_30min/YYYY-MM.parquet` | 2 min (Premium) |
| Rejilla | `python -m src.data.ohlcv_loader --config configs/colab.yaml` | `processed/qqq_30min.parquet` | 1 min |
| FNSPID | `python -m src.data.fnspid --config configs/colab.yaml` | `processed/news_ndx.parquet` | 30 a 60 min (22 GB) |
| Alineación | `python -m src.data.alignment --config configs/colab.yaml` | `processed/news_aligned.parquet` | 1 min |
| Embeddings | `python -m src.data.embeddings --config configs/colab.yaml` | `embeddings/cls_fp16.npy`, `probs.parquet` | 20 min (A100) a 2 h (T4) |
| Entrenamiento | `python -m src.train --config configs/colab.yaml` | `artifacts/`, `mlruns/` | 1 a 3 h |

Cada etapa es reanudable: si la sesión se corta, vuelve a lanzar el mismo comando.
`train.py` salta los pliegues con `model_best.pt` existente y reutiliza `timegan.pt`.
Ablación sin inyección sintética: `python -m src.train --config configs/colab.yaml gan.enabled=false`.

Para ver MLflow: `mlflow ui --backend-store-uri /content/drive/MyDrive/qqq_hybrid/mlruns`
en Colab con un túnel, o sincroniza la carpeta `mlruns/` a tu máquina y ejecuta
`mlflow ui --backend-store-uri ./mlruns`.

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
```

- [ ] **Step 2: Verificación final completa**

Run: `.venv/Scripts/python.exe -m pytest -q && .venv/Scripts/python.exe -m src.train --config configs/smoke.yaml && git status --short`
Expected: suite completa PASSED; run smoke completado; `git status` solo muestra `README.md` modificado (los datos y `mlruns` están ignorados).

- [ ] **Step 3: Commit final**

```bash
git add README.md
git commit -m "docs: README con runbook de Colab, metodología y notas de compatibilidad

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01ApsYbqBRXoUdx7nrDEwnys"
```

---

## Verificación de cobertura de la spec

| Sección de la spec | Tareas |
|---|---|
| 3 Topología y rutas en Drive | 1, 26 |
| 4 Estructura del repositorio | 1 y todas |
| 5.1 Descarga Alpha Vantage | 3 |
| 5.2 Normalización y autodetección de etiqueta | 4 |
| 6.1 Constituyentes NDX | 5 |
| 6.2 Filtrado FNSPID | 5 |
| 6.3 Alineación e invariante de no fuga | 6 |
| 6.4 Embeddings FinBERT reanudables | 7 |
| 7.1 Targets y escalado | 10 |
| 7.2 FFD y búsqueda de d (fijado en pliegue 1) | 8, 24 |
| 7.3 Indicadores sin mirada al futuro | 9 |
| 7.4 Features de noticias in/off | 10 |
| 7.5 mRMR por pliegue | 11, 22 |
| 7.6 Escalado por pliegue | 22 |
| 8.1 Purga y embargo | 12 |
| 8.2 Dataset y ventanas | 13 |
| 9.1 TFT con VSN | 14, 15 |
| 9.2 Rama semántica | 16 |
| 9.3 TTCA con gate | 17 |
| 9.4 Cabezales | 18 |
| 9.5 Pérdida MTL | 18 |
| 10 TimeGAN cWGAN-GP e inyección | 19, 13, 24 |
| 11 Entrenamiento y MLflow | 23, 24 |
| 12 Evaluación y backtest | 20, 24 |
| 13 Visualización | 21 |
| 14 Tests | todas |
| 15 Notebooks | 25 |
| 16, 17 Dependencias y configuración | 1 |
