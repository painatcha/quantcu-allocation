"""Reproduce every number in the report:  python run_all.py

  --refresh    re-download prices from Yahoo Finance (otherwise use data/ cache)
  --synthetic  use fake prices (offline smoke test only; results are meaningless)
"""
import argparse

import numpy as np

from src import config as C
from src import data as D
from src import pipeline as P
from src import posthoc
from src import report

np.random.seed(C.SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    if a.synthetic:
        C.RESULTS_DIR = P.R = report.R = posthoc.R = C.ROOT / "results_synthetic"
        C.FIG_DIR = report.F = C.ROOT / "figures_synthetic"
        daily = D.synthetic()
    else:
        daily = D.download(refresh=a.refresh)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(exist_ok=True)

    rets, extra, rf = D.monthly_data(daily)

    # 1) TRAIN: try every configuration, select one, freeze risk limits
    sel = P.stage_train(rets, extra, rf)
    # 2) TEST: run the frozen selection once
    full, base = P.stage_test(rets, extra, rf)
    # 3) CHECKS
    P.check_self_vs_library(rets)
    P.check_lookahead(rets, rf, full)
    P.check_dsr(rf, sel, full)
    P.check_costs(rf, sel, full, base)
    P.check_risk(rets, rf, sel, full, base)
    P.check_theme_a(rets, rf, sel, full, base)
    P.check_attribution(rets, rf, sel, full)
    # 4) POST-HOC (descriptive only, written after the test was seen; selects nothing)
    posthoc.run(rets, rf)
    # 5) FIGURES + SUMMARY
    report.make_all()


if __name__ == "__main__":
    main()
