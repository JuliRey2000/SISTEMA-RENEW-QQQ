"""Genera exploration.ipynb, validation.ipynb y colab_run.ipynb con nbformat.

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
Las keys (`ALPHAVANTAGE_API_KEY`, `NYT_API_KEY`, `FRED_API_KEY`, `SEC_USER_AGENT`) se leen de los secretos de Colab."""

SETUP_CODE = '''import os, sys
from pathlib import Path

# MLflow 3.16 o superior requiere esta opción para el almacén de disco en Drive
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/JuliRey2000/SISTEMA-RENEW-QQQ.git"
REPO_DIR = Path("/content/qqq_hybrid")

if IN_COLAB:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    if not REPO_DIR.exists():
        os.system(f"git clone {REPO_URL} {REPO_DIR}")
    os.chdir(REPO_DIR)
    os.system("pip install -q -r requirements.txt")
    for secret_name in ("DATABENTO_API_KEY", "ALPHAVANTAGE_API_KEY", "NYT_API_KEY", "FRED_API_KEY", "SEC_USER_AGENT"):
        try:
            val = userdata.get(secret_name)
            if val:
                os.environ[secret_name] = val
        except Exception:
            pass
    if "DATABENTO_API_KEY" not in os.environ:
        print("Sin secreto DATABENTO_API_KEY en Colab: añádelo en el icono de la llave para descargar de Databento")
    CONFIG = "configs/colab.yaml"
else:
    os.chdir(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())
    CONFIG = "configs/smoke.yaml"  # local: datos sintéticos

sys.path.insert(0, str(Path.cwd()))
print("Directorio:", Path.cwd(), "| config:", CONFIG)'''

EXPLORATION_CELLS = [
    new_markdown_cell("# Exploración: velas, noticias (S=4 segmentos), FFD y mRMR\n\nCobertura de la rejilla RTH (2014–2025), distribución de noticias por fuente, categoría y segmento (`company_in`, `company_off`, `macro_in`, `macro_off`), curva de diferenciación fraccional y ranking mRMR sobre el primer pliegue."),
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
    new_markdown_cell("## Noticias por vela: 4 segmentos (`company_in`, `company_off`, `macro_in`, `macro_off`)\n\nLos segmentos `*_off` agrupan premercado, post-cierre, fines de semana, festivos y filas con fecha sin hora (`time_known = 0`, regla D7: `23:59:59 ET` de la fecha $D$)."),
    new_code_cell('''aligned = bundle.aligned
per_bar = aligned.groupby(["ts_close", "segment"]).size().unstack("segment").fillna(0)
print("Artículos por segmento:", aligned["segment"].value_counts().to_dict())
print("Fracción con hora conocida:", round(float(aligned["time_known"].mean()), 3))
display(per_bar.describe())
hour_et = aligned["ts_utc"].dt.tz_convert("America/New_York").dt.hour
hour_et[aligned["time_known"] == 1].value_counts().sort_index().plot(kind="bar", title="hora ET de publicación (hora conocida)"); plt.show()
if not cfg.data.synthetic and paths.news_ndx.exists():
    news = pd.read_parquet(paths.news_ndx, columns=["article_id", "publisher"])
    merged = aligned.merge(news, on="article_id")
    display(merged.groupby("publisher")["time_known"].agg(["size", "mean"]).sort_values("size", ascending=False).head(15))'''),
    new_markdown_cell("## Cobertura de noticias por fuente, categoría y año\n\nEmpalme de `company` (`fnspid` hasta 2023-12 y `av` desde 2024-01) y cobertura continua de `macro` (`nyt` + `fomc`)."),
    new_code_cell('''aligned_cov = bundle.aligned.copy()
aligned_cov["year"] = aligned_cov["ts_utc"].dt.tz_convert("America/New_York").dt.year
by_source_year = aligned_cov.groupby(["year", "source"]).size().unstack("source", fill_value=0)
by_category_year = aligned_cov.groupby(["year", "category"]).size().unstack("category", fill_value=0)
print("Artículos por año y fuente:")
display(by_source_year)
print("Artículos por año y categoría:")
display(by_category_year)
by_category_year.plot(kind="bar", stacked=True, title="artículos por año y categoría"); plt.show()'''),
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
    new_markdown_cell("## Ejemplo de alineación\n\nCinco artículos con su vela asignada. La vela siempre cierra después de la publicación (`ts_effective < ts_close`)."),
    new_code_cell('''sample = aligned.sample(min(5, len(aligned)), random_state=0).copy()
sample["ts_et"] = sample["ts_utc"].dt.tz_convert("America/New_York")
display(sample[["article_id", "ts_et", "ts_close", "category", "source", "segment", "time_known", "entity_weight"]])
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


COLAB_RUN_CELLS = [
    new_markdown_cell("""# Ejecución en Colab: embeddings FinBERT y entrenamiento walk-forward

Este notebook se abre en VS Code y se ejecuta en un servidor de Colab con GPU
(`Select Kernel` > `Colab` > servidor nuevo con GPU). El código se clona de GitHub
en el disco del servidor y los datos y resultados viven en Drive
(`MyDrive/qqq_hybrid`, el `data.root` de `configs/colab.yaml`), para que sobrevivan
si la sesión se corta.

Antes de ejecutarlo: sube a `MyDrive/qqq_hybrid/` el archivo `datos_colab.zip` que
genera `python scripts/empaquetar_para_colab.py` en local."""),
    new_code_cell('''import os, shutil, subprocess, sys
from pathlib import Path

# MLflow 3.16 o superior requiere esta opción para el almacén de disco en Drive
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

REPO_URL = "https://github.com/JuliRey2000/SISTEMA-RENEW-QQQ.git"
BRANCH = "feat/datos-av-noticias"
REPO_DIR = Path("/content/qqq_hybrid")
DATA_ROOT = Path("/content/drive/MyDrive/qqq_hybrid")  # igual que data.root en configs/colab.yaml
CONFIG = "configs/colab.yaml"

from google.colab import drive
drive.mount("/content/drive")
if REPO_DIR.exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--branch", BRANCH, REPO_URL, str(REPO_DIR)], check=True)
os.chdir(REPO_DIR)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
sys.path.insert(0, str(REPO_DIR))
print("Directorio:", Path.cwd(), "| config:", CONFIG)'''),
    new_markdown_cell("## 1. GPU y datos de entrada"),
    new_code_cell('''import torch

if not torch.cuda.is_available():
    raise RuntimeError("El servidor no tiene GPU: elige un servidor de Colab con GPU antes de seguir")
print("GPU:", torch.cuda.get_device_name(0))

# El zip se descomprime solo si es más reciente que el corpus ya presente en Drive
zip_path = DATA_ROOT / "datos_colab.zip"
corpus = DATA_ROOT / "processed" / "news_all.parquet"
if zip_path.exists() and (not corpus.exists() or zip_path.stat().st_mtime > corpus.stat().st_mtime):
    shutil.unpack_archive(zip_path, DATA_ROOT)
    print("Descomprimido", zip_path.name)

required = ["qqq_30min.parquet", "qqq_30min.meta.json", "news_all.parquet", "news_aligned.parquet"]
missing = [name for name in required if not (DATA_ROOT / "processed" / name).exists()]
if missing:
    raise FileNotFoundError(f"Faltan en {DATA_ROOT / 'processed'}: {missing}. Sube datos_colab.zip a {DATA_ROOT}")
for name in required:
    print(f"{name}: {(DATA_ROOT / 'processed' / name).stat().st_size / 1e6:.1f} MB")'''),
    new_markdown_cell("""## 2. Embeddings FinBERT

Reanudable por bloques. Si el corpus cambió desde la última vez, se niega a continuar;
en ese caso añade `--force` al comando."""),
    new_code_cell('''!{sys.executable} -m src.data.embeddings --config {CONFIG}'''),
    new_markdown_cell("""## 3. Entrenamiento walk-forward (7 pliegues)

Si la sesión se corta, vuelve a ejecutar las celdas desde el principio: los pliegues
terminados se reutilizan por su marcador `.done`."""),
    new_code_cell('''!{sys.executable} -m src.train --config {CONFIG}'''),
    new_markdown_cell("""## 4. Empaquetar resultados

Deja en Drive `resultados_colab.zip` con las predicciones fuera de muestra, las métricas
y figuras de MLflow y los JSON de cada pliegue, sin los pesos de los modelos ni los
embeddings (siguen en Drive). Descárgalo y descomprímelo en `data/` del repo local."""),
    new_code_cell('''import zipfile

SKIP_SUFFIXES = {".pt", ".npy", ".done"}
out_zip = DATA_ROOT / "resultados_colab.zip"
n_files = 0
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder in ("artifacts", "mlruns"):
        for path in sorted((DATA_ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix not in SKIP_SUFFIXES:
                zf.write(path, path.relative_to(DATA_ROOT))
                n_files += 1
print(f"{out_zip}: {n_files} archivos, {out_zip.stat().st_size / 1e6:.1f} MB")'''),
]


def build_exploration() -> nbformat.NotebookNode:
    nb = new_notebook(cells=EXPLORATION_CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
    return nb


def build_validation() -> nbformat.NotebookNode:
    nb = new_notebook(cells=VALIDATION_CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
    return nb


def build_colab_run() -> nbformat.NotebookNode:
    nb = new_notebook(cells=COLAB_RUN_CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
    return nb


def main() -> None:
    here = Path(__file__).parent
    nbformat.write(build_exploration(), here / "exploration.ipynb")
    nbformat.write(build_validation(), here / "validation.ipynb")
    nbformat.write(build_colab_run(), here / "colab_run.ipynb")
    print("Notebooks escritos en", here)


if __name__ == "__main__":
    main()
