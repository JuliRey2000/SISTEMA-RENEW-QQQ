"""Tests de figuras (devuelven Figure con ejes) y de registro de artefactos en MLflow."""
import os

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
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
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
