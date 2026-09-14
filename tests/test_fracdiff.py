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


def test_search_tolerates_short_series():
    # serie más corta que la ventana FFD con tau=1e-4 (ancho ~500 puntos)
    # sin crash, devuelve un d finito, la tabla tiene NaNs para d pequeños
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 300))
    result = search_min_d(x, d_step=0.1)  # tau=1e-4 por defecto
    assert np.isfinite(result.d)
    assert np.any(np.isnan(result.table["pvalue"]))  # al menos un d tiene pvalue NaN
