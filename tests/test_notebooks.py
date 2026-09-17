"""Los notebooks se generan con nbformat, validan y contienen las secciones exigidas por la spec."""
from pathlib import Path

import nbformat
import pytest

from notebooks.build_notebooks import build_exploration, build_validation

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def _sources(nb):
    return "\n".join(cell.source for cell in nb.cells)


def _first_code_cell(nb):
    """Primera celda de código, sin depender de la posición de las celdas markdown."""
    for cell in nb.cells:
        if cell.cell_type == "code":
            return cell
    raise AssertionError("el notebook no tiene ninguna celda de código")


def test_exploration_notebook_is_valid_and_complete():
    nb = build_exploration()
    nbformat.validate(nb)
    src = _sources(nb)
    for needle in ("drive.mount", "pip install -q -r requirements.txt", "search_min_d", "mrmr_select", "segment", "time_known", "imputed"):
        assert needle in src, needle
    # R17: verificar MLFLOW_ALLOW_FILE_STORE en la celda de setup
    assert "MLFLOW_ALLOW_FILE_STORE" in _first_code_cell(nb).source


def test_validation_notebook_is_valid_and_complete():
    nb = build_validation()
    nbformat.validate(nb)
    src = _sources(nb)
    for needle in ("mlflow.search_runs", "parentRunId", "oos_predictions", "run_backtest", "gate", "gan_pca"):
        assert needle in src, needle
    # R17: verificar MLFLOW_ALLOW_FILE_STORE en la celda de setup
    assert "MLFLOW_ALLOW_FILE_STORE" in _first_code_cell(nb).source


@pytest.mark.parametrize(
    ("nombre", "builder"),
    [("exploration.ipynb", build_exploration), ("validation.ipynb", build_validation)],
)
def test_los_ipynb_versionados_coinciden_con_los_que_genera_el_modulo(nombre, builder):
    """R41: un notebook editado a mano y no regenerado deja de coincidir y el test falla.

    Se comparan tipo y fuente de cada celda; los `id` que nbformat asigna al azar se
    ignoran porque cambian en cada generación sin que cambie el contenido.
    """
    path = NOTEBOOKS_DIR / nombre
    assert path.exists(), f"falta el notebook versionado {path}"
    versionado = nbformat.read(path, as_version=4)
    generado = builder()
    assert [c.cell_type for c in versionado.cells] == [c.cell_type for c in generado.cells]
    for i, (a, b) in enumerate(zip(versionado.cells, generado.cells)):
        assert a.source == b.source, (
            f"la celda {i} de {nombre} no coincide con build_notebooks.py; "
            f"regenera con `python notebooks/build_notebooks.py`"
        )
