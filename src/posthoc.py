"""Post-hoc, DESCRIPTIVE analyses written after the test result was seen.

Nothing here selects, tunes or changes the strategy; nothing is a new trial for the
Deflated Sharpe count. They only explain (1) why the thesis failed in the test and
(2) how much of the Sharpe gap vs 60/40 could be sampling noise.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as X

R = C.RESULTS_DIR
MEAN_BLOCK = 6        # stationary bootstrap mean block length (months)
N_BOOT = 5000


def rolling_correlation(rets: pd.DataFrame, a="SPY", b="IEF", window=12) -> pd.DataFrame:
    """Rolling correlation of monthly returns: the thesis needs bonds to move
    opposite to stocks (negative correlation)."""
    r = rets.loc[:pd.Timestamp(C.TEST_END), [a, b]].dropna()
    roll = r[a].rolling(window).corr(r[b]).rename(f"corr_{a}_{b}_{window}m")
    roll.to_frame().to_csv(R / "posthoc_rolling_corr.csv", float_format="%.6g")
    periods = {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END),
               "2022": ("2022-01-31", "2022-12-31")}
    out = {k: float(r.loc[pd.Timestamp(s):pd.Timestamp(e)].corr().iloc[0, 1]) for k, (s, e) in periods.items()}
    return roll, out


def _stationary_index(n: int, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994): blocks with geometric length (mean MEAN_BLOCK), wrap around."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < 1.0 / MEAN_BLOCK else (idx[t - 1] + 1) % n
    return idx


def sharpe_diff_bootstrap(net_a: pd.Series, net_b: pd.Series, rf: pd.Series, seed=C.SEED):
    """95% CI of annualised Sharpe(a) - Sharpe(b) with paired stationary bootstrap
    (same resampled months for both series, keeps their correlation and autocorrelation)."""
    df = pd.concat([net_a, net_b], axis=1).dropna()
    ex = df.sub(rf.reindex(df.index).fillna(0.0), axis=0).to_numpy()
    rng = np.random.default_rng(seed)

    def sr(x):
        return x.mean(0) / x.std(0, ddof=1) * np.sqrt(12)

    point = sr(ex)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = sr(ex[_stationary_index(len(ex), rng)])
        diffs[i] = s[0] - s[1]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"months": len(ex), "sharpe_a": float(point[0]), "sharpe_b": float(point[1]),
            "diff": float(point[0] - point[1]), "ci95_low": float(lo), "ci95_high": float(hi),
            "share_boot_diff_gt_0": float((diffs > 0).mean())}


def run(rets: pd.DataFrame, rf: pd.Series):
    sel = json.loads((R / "selection.json").read_text())["selected_config"]
    nets = pd.read_csv(R / "monthly_net_returns.csv", index_col=0, parse_dates=True)
    _, corr = rolling_correlation(rets)
    boot = {}
    for name, (s, e) in {"train": (C.TRAIN_START, C.TRAIN_END), "test": (C.TEST_START, C.TEST_END)}.items():
        part = nets.loc[pd.Timestamp(s):pd.Timestamp(e)]
        boot[name] = sharpe_diff_bootstrap(part[sel], part["60/40 SPY/AGG"], rf)
    out = {"note": "post-hoc, descriptive only; not used for selection; not a trial",
           "selected": sel, "vs": "60/40 SPY/AGG",
           "bootstrap": {"method": "stationary bootstrap (Politis & Romano 1994), paired",
                         "mean_block_months": MEAN_BLOCK, "n_boot": N_BOOT, "seed": C.SEED, **boot},
           "corr_SPY_IEF_monthly": corr}
    (R / "posthoc.json").write_text(json.dumps(out, indent=2))
    return out
