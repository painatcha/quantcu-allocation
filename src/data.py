"""Download and load data.

Source : Yahoo Finance via the `yfinance` package.
Prices : `auto_adjust=True` -> close prices adjusted for dividends AND splits
         (total-return series for the ETFs).
The download date, package version and coverage of every ticker are written
to data/download_log.json so the report can state where and when the data
came from (brief task 2).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C

DAILY_FILE = C.DATA_DIR / "prices_daily.csv"
LOG_FILE = C.DATA_DIR / "download_log.json"


def download(refresh: bool = False) -> pd.DataFrame:
    """Download adjusted daily closes for all tickers and cache them in data/."""
    tickers = C.TICKERS + C.EXTRA_TICKERS
    cached = load_daily() if DAILY_FILE.exists() and not refresh else None
    missing = tickers if cached is None else [t for t in tickers if t not in cached.columns]
    if not missing:
        print(f"[data] using cached {DAILY_FILE.name} (pass --refresh to re-download)")
        return cached

    import yfinance as yf

    # only tickers that are not cached yet are downloaded, so adding a series never
    # silently changes the prices the earlier results were computed from
    raw = yf.download(missing, start=C.DOWNLOAD_START, auto_adjust=True,
                      progress=False, threads=False)
    new = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].set_axis(missing, axis=1)
    new = new.sort_index()
    close = new if cached is None else cached.join(new, how="outer")
    if cached is not None:
        close = close.loc[close.index <= cached.index.max()]       # keep the original end date
    close = close.sort_index()
    C.DATA_DIR.mkdir(exist_ok=True)
    close.to_csv(DAILY_FILE)

    old_log = json.loads(LOG_FILE.read_text()) if LOG_FILE.exists() and cached is not None else {}
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log = {
        "source": "Yahoo Finance (https://finance.yahoo.com) via yfinance",
        "yfinance_version": yf.__version__,
        "downloaded_at_utc": old_log.get("downloaded_at_utc", stamp),
        "added_later": {**old_log.get("added_later", {}), **({t: stamp for t in missing} if cached is not None else {})},
        "adjusted": "auto_adjust=True: prices adjusted for dividends and splits",
        "start_requested": C.DOWNLOAD_START,
        "coverage": {
            t: {
                "first": str(close[t].first_valid_index().date()) if close[t].notna().any() else None,
                "last": str(close[t].last_valid_index().date()) if close[t].notna().any() else None,
                "n_obs": int(close[t].notna().sum()),
            }
            for t in close.columns
        },
    }
    LOG_FILE.write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(f"[data] saved {DAILY_FILE.name} and {LOG_FILE.name}")
    return close


def load_daily() -> pd.DataFrame:
    return pd.read_csv(DAILY_FILE, index_col=0, parse_dates=True).sort_index()


def monthly_data(daily: pd.DataFrame | None = None):
    """Return (asset_returns, extra_returns, rf_monthly) at month-end frequency.

    * asset / benchmark returns: simple returns of month-end adjusted closes.
    * rf: ^IRX is an annualised % yield. The yield observed at the end of month
      t-1 is what an investor earns in month t, so it is lagged one month
      (no look-ahead).
    """
    if daily is None:
        daily = load_daily()
    m = daily.resample("ME").last()
    m = m.loc[: C.TEST_END]

    px = m[C.TICKERS]
    rets = px.pct_change(fill_method=None)

    extra = pd.DataFrame(index=m.index)
    extra["AGG"] = m["AGG"].pct_change(fill_method=None)
    thai_usd = m[C.THAI_BENCHMARK] / m[C.FX_THB]               # THB price / (THB per USD) = USD price
    extra["THAI"] = thai_usd.pct_change(fill_method=None)
    first_needed = pd.Timestamp(C.TRAIN_START)
    if extra["THAI"].loc[first_needed:].isna().any():
        raise SystemExit(f"{C.THAI_BENCHMARK} or {C.FX_THB} has missing months; cannot build the Thai benchmark")
    extra.attrs["thai_ticker"] = f"{C.THAI_BENCHMARK} in USD"

    rf = (m[C.RISK_FREE] / 100.0 / 12.0).shift(1)
    rf.name = "rf"
    return rets, extra, rf


def check_coverage(rets: pd.DataFrame, max_window: int) -> pd.DataFrame:
    """Every asset must have data for the first estimation window + train + test."""
    first_needed = pd.Timestamp(C.TRAIN_START) - pd.offsets.MonthEnd(max_window)
    sub = rets.loc[first_needed: C.TEST_END]
    out = pd.DataFrame({
        "first_return": rets.apply(lambda s: s.first_valid_index()),
        "missing_in_needed_span": sub.isna().sum(),
    })
    out["ok"] = out["missing_in_needed_span"] == 0
    return out


def synthetic(seed: int = C.SEED) -> pd.DataFrame:
    """Fake daily prices with the same columns, ONLY for offline unit tests."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(C.DOWNLOAD_START, C.TEST_END)
    cols = C.TICKERS + C.EXTRA_TICKERS
    n = len(cols)
    a = rng.normal(size=(n, n)) * 0.3
    cov = (a @ a.T + np.eye(n)) * (0.01 ** 2)
    r = rng.multivariate_normal(np.full(n, 0.0003), cov, size=len(idx))
    px = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)
    px[C.RISK_FREE] = 2.0
    return px
