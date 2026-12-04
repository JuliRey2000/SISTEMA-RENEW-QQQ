"""Empaqueta en `datos_colab.zip` lo que Colab necesita para embeddings y entrenamiento.

Uso, desde la raíz del repo:  python scripts/empaquetar_para_colab.py
El zip se sube a `MyDrive/qqq_hybrid/` y `notebooks/colab_run.ipynb` lo descomprime ahí.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import data_paths, load_config  # noqa: E402

REQUIRED = ["qqq_30min.parquet", "qqq_30min.meta.json", "news_all.parquet", "news_aligned.parquet"]
OPTIONAL = ["news_overlap.parquet"]


def main() -> Path:
    paths = data_paths(load_config(ROOT / "configs/default.yaml", base_path=ROOT / "configs/default.yaml"))
    processed = (ROOT / paths.root / "processed").resolve()
    missing = [name for name in REQUIRED if not (processed / name).exists()]
    if missing:
        raise FileNotFoundError(f"Faltan en {processed}: {missing}. Ejecuta antes las etapas de datos")
    out = ROOT / "datos_colab.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in REQUIRED + [n for n in OPTIONAL if (processed / n).exists()]:
            zf.write(processed / name, f"processed/{name}")
            print(f"  {name}: {(processed / name).stat().st_size / 1e6:.1f} MB")
    print(f"Escrito {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    main()
