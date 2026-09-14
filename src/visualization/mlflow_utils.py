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
    """Escribir en archivo temporal y registrar como artefacto en MLflow."""
    artifact_path = artifact_path.replace("\\", "/")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / Path(artifact_path).name
        writer(local)
        parent = str(Path(artifact_path).parent).replace("\\", "/")
        mlflow.log_artifact(str(local), artifact_path=None if parent in ("", ".") else parent)


def log_figure(fig: Figure, artifact_path: str) -> None:
    """Guardar figura matplotlib como PNG en MLflow y cerrar la figura."""
    _log_temp_file(artifact_path, lambda p: fig.savefig(p, dpi=110))
    plt.close(fig)


def log_json(obj: Any, artifact_path: str) -> None:
    """Registrar objeto como JSON en MLflow."""
    _log_temp_file(artifact_path, lambda p: p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8"))


def log_dataframe(df: pd.DataFrame, artifact_path: str) -> None:
    """Registrar DataFrame como CSV en MLflow."""
    _log_temp_file(artifact_path, lambda p: df.to_csv(p, index=False))


def log_params_safe(params: dict[str, Any]) -> None:
    """Registrar parámetros truncando valores a 500 caracteres en lotes de 100."""
    items = [(k, str(v)[:MAX_PARAM_LEN]) for k, v in params.items()]
    for start in range(0, len(items), 100):
        mlflow.log_params(dict(items[start : start + 100]))
