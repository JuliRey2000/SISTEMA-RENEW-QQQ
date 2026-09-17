"""Los notebooks se generan con nbformat, validan y contienen las secciones exigidas por la spec."""
import nbformat

from notebooks.build_notebooks import build_exploration, build_validation


def _sources(nb):
    return "\n".join(cell.source for cell in nb.cells)


def test_exploration_notebook_is_valid_and_complete():
    nb = build_exploration()
    nbformat.validate(nb)
    src = _sources(nb)
    for needle in ("drive.mount", "pip install -q -r requirements.txt", "search_min_d", "mrmr_select", "segment", "time_known", "imputed"):
        assert needle in src, needle
    # R17: verificar MLFLOW_ALLOW_FILE_STORE en la celda de setup
    assert "MLFLOW_ALLOW_FILE_STORE" in nb.cells[2].source


def test_validation_notebook_is_valid_and_complete():
    nb = build_validation()
    nbformat.validate(nb)
    src = _sources(nb)
    for needle in ("mlflow.search_runs", "parentRunId", "oos_predictions", "run_backtest", "gate", "gan_pca"):
        assert needle in src, needle
    # R17: verificar MLFLOW_ALLOW_FILE_STORE en la celda de setup
    assert "MLFLOW_ALLOW_FILE_STORE" in nb.cells[2].source
