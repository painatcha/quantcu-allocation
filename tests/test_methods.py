"""Unit tests: python -m pytest -q"""
import numpy as np
import pandas as pd

from src import backtest as B
from src import methods as M
from src import metrics as X

rng = np.random.default_rng(2026)


def _cov(n=8):
    a = rng.normal(size=(60, n)) * 0.03
    return M.sample_cov(a), a


def test_cov_matches_numpy():
    c, a = _cov()
    assert np.abs(c - np.cov(a, rowvar=False)).max() < 1e-15


def test_projection_feasible():
    w = M.project_capped_simplex(rng.normal(size=8), 0.35)
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all() and (w <= 0.35 + 1e-12).all()


def test_min_variance_matches_scipy_and_constraints():
    c, _ = _cov()
    a, b = M.min_variance_pg(c, 0.35), M.min_variance_scipy(c, 0.35)
    assert abs(a.sum() - 1) < 1e-10 and (a >= 0).all() and (a <= 0.35 + 1e-12).all()
    assert a @ c @ a <= b @ c @ b + 1e-15
    assert np.abs(a - b).max() < 1e-4


def test_risk_parity_equal_contributions():
    c, _ = _cov()
    w = M.risk_parity_ccd(c)
    rc = M.risk_contribution(w, c)
    assert np.abs(rc - 1 / 8).max() < 1e-9
    assert np.abs(w - M.risk_parity_scipy(c)).max() < 1e-6


def test_no_lookahead_in_weights():
    """Changing the return of the month being held must not change its weights."""
    idx = pd.date_range("2000-01-31", periods=100, freq="ME")
    r = pd.DataFrame(rng.normal(0.005, 0.03, size=(100, 4)), idx, list("ABCD"))
    rf = pd.Series(0.0, idx)
    a = B.strategy(r, rf, "min_variance", 36, idx[50], idx[60], cap=1.0)
    r2 = r.copy()
    r2.iloc[55] = 0.5                      # shock the return of month 55
    b = B.strategy(r2, rf, "min_variance", 36, idx[50], idx[60], cap=1.0)
    assert np.allclose(a.weights.iloc[:6], b.weights.iloc[:6])   # months 50..55 unchanged


def test_turnover_and_cost():
    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    r = pd.DataFrame({"A": [0.1, 0.0, 0.0], "B": [0.0, 0.0, 0.0]}, idx)
    bt = B.fixed_mix(r, {"A": 0.5, "B": 0.5}, idx[0], idx[-1], cost_bps=10)
    assert abs(bt.turnover.iloc[0] - 1.0) < 1e-12           # buy from cash
    drift_a = 0.55 / 1.05
    assert abs(bt.turnover.iloc[1] - 2 * (drift_a - 0.5)) < 1e-12
    assert abs(bt.net.iloc[0] - (0.05 - 0.001)) < 1e-12


def test_var_es():
    s = pd.Series(np.arange(-20, 80) / 100)              # 100 months
    var, es = X.var_es(s)
    assert abs(var - 0.16) < 1e-12 and abs(es - 0.18) < 1e-12
