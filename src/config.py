"""All design choices, fixed BEFORE any experiment is run.

Changing anything in this file after the test period has been run
invalidates the out-of-sample result (brief, task 2 and 3).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SEED = 2026  # nothing in the pipeline is random; kept for completeness

# ---------------------------------------------------------------- universe
# 8 US-listed ETFs, all with data before 2005 so every asset covers the
# whole estimation + train + test period (Theme A caution box).
ASSETS = {
    "SPY": "หุ้นสหรัฐ (S&P 500)",
    "EFA": "หุ้นประเทศพัฒนาแล้วนอกสหรัฐ",
    "EEM": "หุ้นตลาดเกิดใหม่",
    "IEF": "พันธบัตรรัฐบาลสหรัฐ 7-10 ปี",
    "TLT": "พันธบัตรรัฐบาลสหรัฐ 20+ ปี",
    "LQD": "หุ้นกู้เอกชน investment grade",
    "GLD": "ทองคำ",
    "VNQ": "อสังหาริมทรัพย์สหรัฐ (REIT)",
}
TICKERS = list(ASSETS)

# baselines
BASELINE_6040 = {"SPY": 0.60, "AGG": 0.40}   # classic 60/40, AGG = US aggregate bonds
THAI_BENCHMARK = "TDEX.BK"   # ThaiDEX SET50 ETF: investable Thai benchmark on Yahoo (SET TRI is not on Yahoo)
FX_THB = "THB=X"             # THB per 1 USD; converts TDEX.BK to USD so every portfolio is in the same currency
RISK_FREE = "^IRX"           # 13-week US T-bill rate (discount basis), % per year; monthly rf ~ rate / 12

EXTRA_TICKERS = ["AGG", THAI_BENCHMARK, FX_THB, RISK_FREE]

DOWNLOAD_START = "2004-01-01"

# ---------------------------------------------------------------- split
# Fixed before experiments. Train >= 3y, test >= 2y.
TRAIN_START = "2010-01-31"
TRAIN_END = "2019-12-31"
TEST_START = "2020-01-31"
TEST_END = "2026-11-30"   # last complete month available when the project was built

# stress windows reported separately (brief task 2)
STRESS_WINDOWS = {
    "2022 rate hikes (Jan-Oct 2022)": ("2022-01-31", "2022-10-31"),
    "COVID crash (Feb-Mar 2020)": ("2020-02-29", "2020-03-31"),
}

# ---------------------------------------------------------------- strategy grid
# dimension 1: weighting method, dimension 2: estimation window (months)
METHODS = ["min_variance", "risk_parity", "max_sharpe"]
WINDOWS = [36, 60]
WEIGHT_CAP = 0.35      # max weight per asset (lesson from the example report: weights concentrate)
REBALANCE = "monthly"  # end of every month

COST_BPS = 10.0        # one-way cost per unit of turnover
COST_MULT_STRESS = 2.0 # brief task 6: rerun at 2x cost

# ---------------------------------------------------------------- selection & pass rule
SELECTION_RULE = "highest train Sharpe ratio after costs"
PASS_RULE = "test Sharpe after costs > Sharpe of every baseline in the test period"

# ---------------------------------------------------------------- risk limits (set from TRAIN)
ANNUAL_LOSS_LIMIT = -0.25   # fund constraint: calendar-year loss must not exceed 25%
KILL_MULT_MDD = 1.5         # kill rule: drawdown deeper than 1.5 x train max drawdown
