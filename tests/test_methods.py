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


def test_backtest_weights_feasible_every_month():
    """Every month of every method: long only, sums to 100%, cap respected (cap not used by risk parity)."""
    idx = pd.date_range("2000-01-31", periods=90, freq="ME")
    r = pd.DataFrame(rng.normal(0.005, 0.04, size=(90, 6)), idx, list("ABCDEF"))
    rf = pd.Series(0.001, idx)
    for m in ("min_variance", "risk_parity", "max_sharpe"):
        w = B.strategy(r, rf, m, 36, idx[40], idx[-1], cap=0.35).weights
        assert np.allclose(w.sum(axis=1), 1, atol=1e-9)
        assert (w.values >= -1e-12).all()
        if m != "risk_parity":
            assert (w.values <= 0.35 + 1e-9).all()


def test_expected_max_sr_and_dsr():
    # with no spread between trials the luck hurdle is zero
    assert X.expected_max_sr(0.0, 10) == 0.0
    # the hurdle grows with the number of trials
    assert X.expected_max_sr(0.01, 50) > X.expected_max_sr(0.01, 6) > 0
    ex = pd.Series(rng.normal(0.01, 0.02, 240))
    d = X.deflated_sharpe(ex, [0.3, 0.35, 0.4, 0.45])
    assert 0 <= d["DSR"] <= 1
    assert abs(X.dsr_from_sr0(ex, d["sr0_expected_max"]) - d["DSR"]) < 1e-12
    # a much higher hurdle must give a lower DSR
    assert X.dsr_from_sr0(ex, 1.0) < d["DSR"]


def test_kill_switch():
    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    net = pd.Series([0.01, -0.05, -0.05, 0.10, 0.10, 0.10], idx)
    rf = pd.Series(0.002, idx)
    out, kill = B.kill_switch(net, rf, dd_limit=0.08, cost_bps=10)
    assert kill == idx[2]                         # drawdown after month 3 is about -9.7%
    assert (out.iloc[:3] == net.iloc[:3]).all()   # unchanged up to and including the kill month
    assert abs(out.iloc[3] - (0.002 - 0.001)) < 1e-12   # T-bill minus one exit cost
    assert (out.iloc[4:] == 0.002).all()
    same, none = B.kill_switch(net, rf, dd_limit=0.5, cost_bps=10)
    assert none is None and same.equals(net)


def test_breakeven_cost():
    from src import pipeline as P
    idx = pd.date_range("2010-01-31", periods=60, freq="ME")
    rf = pd.Series(0.0, idx)
    g = pd.Series(rng.normal(0.01, 0.02, 60), idx)
    strat = B.BTResult("s", g, g, pd.Series(1.0, idx), pd.DataFrame(), 0.0)          # trades a lot
    base = B.BTResult("b", g - 0.002, g - 0.002, pd.Series(0.0, idx), pd.DataFrame(), 0.0)
    be = P.breakeven_cost(strat, {"b": base}, rf, idx[0], idx[-1])
    assert abs(be["breakeven_bps"] - 20.0) < 1e-6    # 20 bps per month x turnover 1 = the 0.2% edge
    lose = P.breakeven_cost(base, {"s": strat.with_cost(0)}, rf, idx[0], idx[-1])
    assert lose["breakeven_bps"] is None


def test_linear_algebra_helpers_match_numpy():
    from src.methods import largest_eigenvalue, solve_linear
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 8))
    cov = np.cov(x, rowvar=False)
    assert abs(largest_eigenvalue(cov) - np.linalg.eigvalsh(cov).max()) < 1e-10
    a = rng.normal(size=(9, 9)); b = rng.normal(size=9)
    assert np.allclose(solve_linear(a, b), np.linalg.solve(a, b), atol=1e-10)
