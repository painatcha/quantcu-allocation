"""Performance, risk and validation statistics (monthly data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def sharpe(net: pd.Series, rf: pd.Series, annualise: bool = True) -> float:
    ex = (net - rf.reindex(net.index).fillna(0.0)).dropna()
    s = ex.mean() / ex.std(ddof=1)
    return float(s * np.sqrt(12)) if annualise else float(s)


def ann_return(net: pd.Series) -> float:
    return float((1 + net).prod() ** (12 / len(net)) - 1)


def ann_vol(net: pd.Series) -> float:
    return float(net.std(ddof=1) * np.sqrt(12))


def drawdown(net: pd.Series) -> pd.Series:
    w = (1 + net).cumprod()
    return w / w.cummax().clip(lower=1.0) - 1


def max_drawdown(net: pd.Series) -> float:
    return float(drawdown(net).min())


def var_es(net: pd.Series, level: float = 0.95):
    """Historical VaR and ES of monthly returns, reported as positive losses."""
    x = np.sort(net.dropna().values)
    k = int(np.floor((1 - level) * len(x)))       # number of tail observations
    k = max(k, 1)
    var = -x[k - 1]                                # k-th worst month
    es = -x[:k].mean()                             # mean of the k worst months
    return float(var), float(es)


def calendar_years(net: pd.Series) -> pd.Series:
    return (1 + net).groupby(net.index.year).prod() - 1


def summary(name: str, net: pd.Series, rf: pd.Series, turnover: pd.Series) -> dict:
    return {
        "name": name,
        "months": len(net),
        "sharpe": sharpe(net, rf),
        "ann_return": ann_return(net),
        "ann_vol": ann_vol(net),
        "max_dd": max_drawdown(net),
        "turnover_per_year": float(turnover.reindex(net.index).dropna().mean() * 12),
        "worst_year": float(calendar_years(net).min()),
    }


def tracking_error(a: pd.Series, b: pd.Series) -> float:
    d = (a - b).dropna()
    return float(d.std(ddof=1) * np.sqrt(12))


# ------------------------------------------------------------------ Deflated Sharpe
def expected_max_sr(var_sr: float, n_trials: int) -> float:
    """E[max SR] of n_trials unskilled strategies (Bailey & Lopez de Prado 2014, eq. for SR0)."""
    if n_trials < 2:
        return 0.0
    g = 0.5772156649015329
    return float(np.sqrt(var_sr) * ((1 - g) * norm.ppf(1 - 1 / n_trials)
                                    + g * norm.ppf(1 - 1 / (n_trials * np.e))))


def dsr_from_sr0(excess: pd.Series, sr0: float) -> float:
    """Probability that the true (monthly) Sharpe exceeds sr0, adjusting for skew and kurtosis."""
    x = excess.dropna().values
    t = len(x)
    sr = x.mean() / x.std(ddof=1)
    skew = float(pd.Series(x).skew())
    kurt = float(pd.Series(x).kurt()) + 3.0
    z = (sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(norm.cdf(z))


def deflated_sharpe(excess: pd.Series, sr_trials: list[float]) -> dict:
    """All Sharpe ratios here are per-period (monthly), NOT annualised."""
    x = excess.dropna().values
    t = len(x)
    sr = x.mean() / x.std(ddof=1)
    skew = float(pd.Series(x).skew())
    kurt = float(pd.Series(x).kurt()) + 3.0           # pandas gives excess kurtosis
    sr0 = expected_max_sr(float(np.var(sr_trials, ddof=1)), len(sr_trials))
    z = (sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return {"sr_monthly": float(sr), "n_trials": len(sr_trials), "var_sr_trials": float(np.var(sr_trials, ddof=1)),
            "sr0_expected_max": sr0, "skew": skew, "kurtosis": kurt, "T": t, "DSR": float(norm.cdf(z))}
