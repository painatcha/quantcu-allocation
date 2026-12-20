"""Stages of the study. Run in order by run_all.py.

  train  -> all configurations on TRAIN only, pick one, set risk limits  (results/selection.json)
  test   -> run the frozen selection on TEST once                          (results/test_*.csv)
  checks -> self-written vs library, look-ahead, DSR, costs, risk, theme A extras
  report -> figures/ and results/summary.md
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import data as D
from . import methods as M
from . import metrics as X

R = C.RESULTS_DIR
FIRST_HOLD = C.TRAIN_START                      # first month held
GRID = [(m, w) for m in C.METHODS for w in C.WINDOWS]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cfg_name(m, w):
    return f"{m}_{w}m"


def _save(df: pd.DataFrame, name: str, **kw):
    R.mkdir(exist_ok=True)
    df.to_csv(R / name, float_format="%.6g", **kw)


def _period(s: pd.Series, start, end):
    return s.loc[pd.Timestamp(start): pd.Timestamp(end)]


def baselines(rets, extra, rf, last):
    allr = rets.join(extra)
    ew = B.fixed_mix(rets, {t: 1 / len(C.TICKERS) for t in C.TICKERS}, FIRST_HOLD, last, name="equal_weight")
    s6040 = B.fixed_mix(allr, C.BASELINE_6040, FIRST_HOLD, last, name="60/40 SPY/AGG")
    thai = B.buy_and_hold(extra["THAI"], FIRST_HOLD, last, name=f"Thai benchmark ({extra.attrs['thai_ticker']})")
    return {b.name: b for b in (ew, s6040, thai)}


# ====================================================================== TRAIN
def stage_train(rets, extra, rf):
    cov = D.check_coverage(rets, max(C.WINDOWS))
    _save(cov, "data_coverage.csv")
    if not cov["ok"].all():
        raise SystemExit(f"assets missing data:\n{cov}")

    rows, runs = [], {}
    for m, w in GRID:
        bt = B.strategy(rets, rf, m, w, FIRST_HOLD, C.TRAIN_END)
        runs[bt.name] = bt
        s = X.summary(bt.name, bt.net, rf, bt.turnover)
        rows.append({"logged_at_utc": _now(), "config": bt.name, "method": m, "window_months": w,
                     "weight_cap": C.WEIGHT_CAP if m != "risk_parity" else None,
                     "cost_bps": C.COST_BPS, "period": "train", **{k: v for k, v in s.items() if k != "name"}})
    log = pd.DataFrame(rows)
    _save(log, "config_log.csv", index=False)      # every configuration tried (appendix)

    base = baselines(rets, extra, rf, C.TRAIN_END)
    btab = pd.DataFrame([X.summary(n, b.net, rf, b.turnover) for n, b in base.items()])
    _save(btab, "train_baselines.csv", index=False)

    best = log.sort_values("sharpe", ascending=False).iloc[0]
    sel = runs[best["config"]]
    var95, es95 = X.var_es(sel.net)
    mdd = -X.max_drawdown(sel.net)
    best_base = btab.sort_values("sharpe", ascending=False).iloc[0]["name"]
    selection = {
        "decided_at_utc": _now(),
        "rule": C.SELECTION_RULE,
        "pass_rule": C.PASS_RULE,
        "selected_config": best["config"],
        "method": best["method"],
        "window_months": int(best["window_months"]),
        "train_sharpe": float(best["sharpe"]),
        "best_baseline_train": best_base,
        "risk_limits_from_train": {
            "monthly_VaR95": var95,
            "monthly_ES95": es95,
            "train_max_drawdown": mdd,
            "limit_monthly_loss": f"monthly loss should not exceed train ES95 = {es95:.4f}",
            "annual_loss_limit": C.ANNUAL_LOSS_LIMIT,
            "kill_rule": f"stop and hold T-bills from next month when drawdown > {C.KILL_MULT_MDD} x train MDD",
            "kill_drawdown": C.KILL_MULT_MDD * mdd,
        },
        "split": {"train": [C.TRAIN_START, C.TRAIN_END], "test": [C.TEST_START, C.TEST_END]},
        "cost_bps": C.COST_BPS,
    }
    (R / "selection.json").write_text(json.dumps(selection, indent=2))
    print(f"[train] selected {best['config']} (train Sharpe {best['sharpe']:.2f}); limits frozen in selection.json")
    return selection


# ====================================================================== TEST
def _selection():
    sel = json.loads((R / "selection.json").read_text())
    frozen = {k: v for k, v in sel.items() if k != "decided_at_utc"}   # timestamps differ on every rerun
    return sel, hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:12]


def run_full(rets, rf, method, window, lookahead=0, cost=C.COST_BPS):
    return B.strategy(rets, rf, method, window, FIRST_HOLD, C.TEST_END, cost_bps=cost, lookahead=lookahead)


def stage_test(rets, extra, rf):
    sel, h = _selection()
    # record every test run: the split and selection must never change after the first one
    logf = R / "test_run_log.json"
    hist = json.loads(logf.read_text()) if logf.exists() else []
    if hist and hist[0]["selection_sha"] != h:
        print("[test] WARNING: selection.json changed after the test period was first run!")
    hist.append({"run_at_utc": _now(), "selection_sha": h, "selected": sel["selected_config"]})
    logf.write_text(json.dumps(hist, indent=2))

    rows = []
    full = {}
    for m, w in GRID:
        bt = run_full(rets, rf, m, w)
        full[bt.name] = bt
        for per, (a, b) in {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items():
            s = X.summary(bt.name, _period(bt.net, a, b), rf, bt.turnover)
            rows.append({"config": bt.name, "period": per, "selected": bt.name == sel["selected_config"], **s})
    base = baselines(rets, extra, rf, C.TEST_END)
    for n, bt in base.items():
        for per, (a, b) in {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items():
            s = X.summary(n, _period(bt.net, a, b), rf, bt.turnover)
            rows.append({"config": n, "period": per, "selected": False, "baseline": True, **s})
    tab = pd.DataFrame(rows)
    tab["baseline"] = tab["baseline"].fillna(False).astype(bool)
    _save(tab, "results_all_configs.csv", index=False)

    chosen = full[sel["selected_config"]]
    _save(chosen.weights, "selected_weights.csv")
    nets = pd.DataFrame({k: v.net for k, v in {**full, **base}.items()})
    _save(nets, "monthly_net_returns.csv")
    print(f"[test] ran {sel['selected_config']} on test period")
    return full, base


# ====================================================================== CHECKS
def check_self_vs_library(rets):
    """Max |difference| over every rebalance date (train+test) and both windows."""
    idx = rets.index
    hold = idx[(idx >= pd.Timestamp(FIRST_HOLD)) & (idx <= pd.Timestamp(C.TEST_END))]
    d = {"cov": 0.0, "mv": 0.0, "rp": 0.0}
    for w in C.WINDOWS:
        for mth in hold:
            p = idx.get_loc(mth) - 1
            x = rets.iloc[p - w + 1: p + 1].values
            c1, c2 = M.sample_cov(x), M.library_cov(x)
            d["cov"] = max(d["cov"], np.abs(c1 - c2).max())
            d["mv"] = max(d["mv"], np.abs(M.min_variance_pg(c1, C.WEIGHT_CAP) - M.min_variance_scipy(c1, C.WEIGHT_CAP)).max())
            d["rp"] = max(d["rp"], np.abs(M.risk_parity_ccd(c1) - M.risk_parity_scipy(c1)).max())
    tab = pd.DataFrame([
        {"self_written": "Sample covariance (src/methods.py: sample_cov)", "library": "numpy.cov", "max_abs_diff": d["cov"], "compared_on": "every matrix element"},
        {"self_written": f"Minimum variance, cap {C.WEIGHT_CAP:.0%} (projected gradient, min_variance_pg)", "library": "scipy.optimize.minimize SLSQP", "max_abs_diff": d["mv"], "compared_on": "weights"},
        {"self_written": "Risk parity (coordinate descent, risk_parity_ccd)", "library": "scipy.optimize.minimize L-BFGS-B", "max_abs_diff": d["rp"], "compared_on": "weights"},
    ])
    tab["rebalance_dates_x_windows"] = len(hold) * len(C.WINDOWS)
    _save(tab, "self_vs_library.csv", index=False)
    return tab


def check_lookahead(rets, rf, full):
    rows = []
    for m, w in GRID:
        la = run_full(rets, rf, m, w, lookahead=1)
        ok = full[_cfg_name(m, w)]
        for per, (a, b) in {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items():
            rows.append({"config": _cfg_name(m, w), "period": per,
                         "sharpe_correct": X.sharpe(_period(ok.net, a, b), rf),
                         "sharpe_lookahead_1m": X.sharpe(_period(la.net, a, b), rf)})
    tab = pd.DataFrame(rows)
    tab["change"] = tab["sharpe_lookahead_1m"] - tab["sharpe_correct"]
    _save(tab, "lookahead_test.csv", index=False)
    return tab


def check_dsr(rf, sel, full):
    trials = [X.sharpe(_period(full[_cfg_name(m, w)].net, C.TRAIN_START, C.TRAIN_END), rf, annualise=False) for m, w in GRID]
    chosen = _period(full[sel["selected_config"]].net, C.TRAIN_START, C.TRAIN_END)
    out = X.deflated_sharpe(chosen - rf.reindex(chosen.index).fillna(0), trials)
    (R / "deflated_sharpe.json").write_text(json.dumps(out, indent=2))
    return out


def _sr_at_cost(bt, rf, cost, a, b):
    return X.sharpe(_period(bt.with_cost(cost).net, a, b), rf)


def breakeven_cost(bt, bases, rf, a, b, hi=2000.0):
    """Cost (bps per unit turnover, same for strategy and baselines) at which the
    strategy Sharpe equals the best baseline Sharpe."""
    def gap(c):
        return _sr_at_cost(bt, rf, c, a, b) - max(_sr_at_cost(x, rf, c, a, b) for x in bases.values())
    if gap(0.0) <= 0:
        return {"breakeven_bps": None, "note": "strategy loses to the best baseline even at zero cost", "gap_at_0": gap(0.0)}
    if gap(hi) > 0:
        return {"breakeven_bps": None, "note": f"still ahead at {hi:.0f} bps", "gap_at_0": gap(0.0)}
    lo_, hi_ = 0.0, hi
    for _ in range(60):
        mid = 0.5 * (lo_ + hi_)
        lo_, hi_ = (mid, hi_) if gap(mid) > 0 else (lo_, mid)
    return {"breakeven_bps": 0.5 * (lo_ + hi_), "note": "", "gap_at_0": gap(0.0)}


def check_costs(rf, sel, full, base):
    bt = full[sel["selected_config"]]
    rows = []
    for per, (a, b) in {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items():
        for name, x in {sel["selected_config"]: bt, **base}.items():
            rows.append({"period": per, "portfolio": name,
                         **{f"sharpe_{c:g}bps": _sr_at_cost(x, rf, c, a, b) for c in (0, C.COST_BPS, C.COST_BPS * C.COST_MULT_STRESS)}})
    tab = pd.DataFrame(rows)
    _save(tab, "cost_sensitivity.csv", index=False)
    be = {per: breakeven_cost(bt, base, rf, a, b) for per, (a, b) in
          {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items()}
    (R / "breakeven_cost.json").write_text(json.dumps(be, indent=2))
    return tab, be


def check_risk(rets, rf, sel, full, base):
    lim = sel["risk_limits_from_train"]
    bt = full[sel["selected_config"]]
    test = _period(bt.net, C.TEST_START, C.TEST_END)
    dd = X.drawdown(test)
    with_rule, kill = B.kill_switch(test, rf, lim["kill_drawdown"], C.COST_BPS)
    out = {
        "train_limits": lim,
        "test_months": len(test),
        "test_months_loss_beyond_VaR95": int((test < -lim["monthly_VaR95"]).sum()),
        "test_months_loss_beyond_ES95_limit": int((test < -lim["monthly_ES95"]).sum()),
        "expected_share_beyond_VaR95": 0.05,
        "test_max_drawdown": float(dd.min()),
        "test_max_drawdown_date": str(dd.idxmin().date()),
        "kill_rule_triggered": str(kill.date()) if kill is not None else None,
        "continue_to_end": {"ann_return": X.ann_return(test), "max_dd": X.max_drawdown(test), "sharpe": X.sharpe(test, rf)},
        "stop_by_rule": {"ann_return": X.ann_return(with_rule), "max_dd": X.max_drawdown(with_rule), "sharpe": X.sharpe(with_rule, rf)},
    }
    (R / "risk_test.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"continue": test, "stop_by_kill_rule": with_rule}).to_csv(R / "kill_rule_paths.csv")

    # annual 25% loss limit, strategy and baselines, train and test
    yrs = {sel["selected_config"]: X.calendar_years(_period(bt.net, C.TRAIN_START, C.TEST_END))}
    for n, b in base.items():
        yrs[n] = X.calendar_years(_period(b.net, C.TRAIN_START, C.TEST_END))
    ytab = pd.DataFrame(yrs)
    ytab.index.name = "year"
    _save(ytab, "calendar_year_returns.csv")
    split_year = pd.Timestamp(C.TEST_START).year
    breach = pd.DataFrame({
        "train_years_breaching_25pct": (ytab[ytab.index < split_year] < C.ANNUAL_LOSS_LIMIT).sum(),
        "test_years_breaching_25pct": (ytab[ytab.index >= split_year] < C.ANNUAL_LOSS_LIMIT).sum(),
        "worst_year_train": ytab[ytab.index < split_year].min(),
        "worst_year_test": ytab[ytab.index >= split_year].min(),
    })
    breach.index.name = "portfolio"
    _save(breach, "annual_limit_breaches.csv")

    # stress windows
    srows = []
    for label, (a, b) in C.STRESS_WINDOWS.items():
        r = {"window": label}
        for n, x in {sel["selected_config"]: bt, **base}.items():
            r[n] = float((1 + _period(x.net, a, b)).prod() - 1)
        for t in C.TICKERS:
            r[t] = float((1 + _period(rets[t], a, b)).prod() - 1)
        srows.append(r)
    _save(pd.DataFrame(srows), "stress_windows.csv", index=False)
    return out, breach


def check_theme_a(rets, rf, sel, full, base):
    bt = full[sel["selected_config"]]
    w = sel["window_months"]
    idx = rets.index
    test = _period(bt.net, C.TEST_START, C.TEST_END)
    trough = X.drawdown(test).idxmin()
    rows = []
    for label, month in {"test start": pd.Timestamp(C.TEST_START), "deepest drawdown": trough}.items():
        p = idx.get_loc(month) - 1                       # decision date = end of previous month
        cov = M.sample_cov(rets.iloc[p - w + 1: p + 1].values)
        wt = bt.weights.loc[month].values
        rc = M.risk_contribution(wt, cov)
        for t, a, r in zip(C.TICKERS, wt, rc):
            rows.append({"when": label, "weights_decided_on": str(idx[p].date()), "month_held": str(month.date()),
                         "asset": t, "weight": a, "risk_contribution": r, "rc_minus_weight": r - a})
    rc = pd.DataFrame(rows)
    _save(rc, "risk_contribution.csv", index=False)

    te = []
    for per, (a, b) in {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items():
        srs = {n: X.sharpe(_period(x.net, a, b), rf) for n, x in base.items()}
        best = max(srs, key=srs.get)
        for n, x in base.items():
            te.append({"period": per, "baseline": n, "baseline_sharpe": srs[n], "is_best_baseline": n == best,
                       "tracking_error_ann": X.tracking_error(_period(bt.net, a, b), _period(x.net, a, b))})
    tet = pd.DataFrame(te)
    _save(tet, "tracking_error.csv", index=False)
    return rc, tet
