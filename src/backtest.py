"""Walk-forward monthly backtest with turnover costs.

Timing (no look-ahead):
  * at month-end t we know returns up to and including month t;
  * weights for month t+1 are estimated from the `window` months ending at t;
  * the portfolio is rebalanced at the close of t, paying
        cost = cost_bps/10_000 * turnover,
    turnover = sum_i |w_new_i - w_drift_i|  (w_drift = weights after month t moved them);
  * net return of month t+1 = w_new . r_{t+1} - cost.

`lookahead=1` deliberately shifts the estimation window one month forward so
the weights for month t+1 SEE r_{t+1} (brief task 6, look-ahead test).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from . import methods as M


@dataclass
class BTResult:
    name: str
    net: pd.Series                 # net monthly return, indexed by the month it was earned
    gross: pd.Series
    turnover: pd.Series            # turnover traded at the start of that month
    weights: pd.DataFrame          # target weights held during that month
    cost_bps: float
    meta: dict = field(default_factory=dict)

    def with_cost(self, cost_bps: float) -> "BTResult":
        """Same trades, different cost level (weights do not depend on cost)."""
        net = self.gross - cost_bps / 1e4 * self.turnover
        return BTResult(self.name, net, self.gross, self.turnover, self.weights, cost_bps, self.meta)


def _simulate(target: pd.DataFrame, rets: pd.DataFrame, cost_bps: float, name: str, meta=None) -> BTResult:
    """target.loc[m] = weights held during month m (decided at end of m-1)."""
    months = target.index
    r = rets.loc[months, target.columns].fillna(0.0).values
    w_tgt = target.values
    n = w_tgt.shape[1]
    drift = np.zeros(n)                      # start in cash
    gross, turn = np.empty(len(months)), np.empty(len(months))
    for k in range(len(months)):
        w = w_tgt[k]
        turn[k] = np.abs(w - drift).sum()
        g = w @ r[k]
        gross[k] = g
        drift = w * (1 + r[k]) / (1 + g)
    gross = pd.Series(gross, months)
    turn = pd.Series(turn, months)
    net = gross - cost_bps / 1e4 * turn
    return BTResult(name, net, gross, turn, target, cost_bps, meta or {})


def strategy(rets: pd.DataFrame, rf: pd.Series, method: str, window: int,
             first_month: str, last_month: str, cost_bps: float = C.COST_BPS,
             cap: float = C.WEIGHT_CAP, lookahead: int = 0) -> BTResult:
    idx = rets.index
    hold_months = idx[(idx >= pd.Timestamp(first_month)) & (idx <= pd.Timestamp(last_month))]
    rows = []
    for m in hold_months:
        pos = idx.get_loc(m)              # month being held
        end = pos - 1 + lookahead         # last month allowed in the estimation window
        win = rets.iloc[end - window + 1: end + 1]
        if win.isna().any().any() or len(win) < window:
            raise ValueError(f"incomplete estimation window for {m.date()}")
        w = M.weights(method, win.values, rf.iloc[end - window + 1: end + 1].fillna(0).values, cap)
        rows.append(w)
    target = pd.DataFrame(rows, index=hold_months, columns=rets.columns)
    name = f"{method}_{window}m" + (f"_LOOKAHEAD{lookahead}" if lookahead else "")
    return _simulate(target, rets, cost_bps, name,
                     {"method": method, "window": window, "cap": cap, "lookahead": lookahead})


def fixed_mix(rets: pd.DataFrame, mix: dict, first_month: str, last_month: str,
              cost_bps: float = C.COST_BPS, name: str = "fixed") -> BTResult:
    """Constant-weight portfolio rebalanced back to `mix` every month."""
    idx = rets.index
    hold = idx[(idx >= pd.Timestamp(first_month)) & (idx <= pd.Timestamp(last_month))]
    target = pd.DataFrame([[mix.get(c, 0.0) for c in mix] for _ in hold], index=hold, columns=list(mix))
    return _simulate(target, rets[list(mix)], cost_bps, name)


def buy_and_hold(series: pd.Series, first_month: str, last_month: str, name: str) -> BTResult:
    s = series.loc[first_month:last_month]
    turn = pd.Series(0.0, s.index)          # benchmark index proxy: no trading cost charged
    return BTResult(name, s, s, turn, pd.DataFrame({name: 1.0}, index=s.index), 0.0)


def kill_switch(net: pd.Series, rf: pd.Series, dd_limit: float, cost_bps: float,
                exit_turnover: float = 1.0):
    """Follow the strategy until its drawdown (from the start of `net`) is deeper
    than dd_limit (positive number), then hold T-bills from the next month on.
    Returns (series_with_rule, kill_date or None)."""
    wealth = (1 + net).cumprod()
    dd = wealth / wealth.cummax().clip(lower=1.0) - 1
    hit = dd[dd < -dd_limit]
    if hit.empty:
        return net.copy(), None
    kill = hit.index[0]
    out = net.copy()
    after = out.index > kill
    out[after] = rf.reindex(out.index)[after].fillna(0.0)
    first_after = out.index[after]
    if len(first_after):
        out[first_after[0]] -= cost_bps / 1e4 * exit_turnover   # selling everything once
    return out, kill
