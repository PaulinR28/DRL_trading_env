"""Single source of truth for dates, paths and environment parameters."""

from pathlib import Path

import pandas as pd

# Paths (resolved from the package location, so scripts work from any cwd)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "eval"
RUNS_DIR = PROJECT_ROOT / "runs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Fixed evaluation window shared by all students (UTC, end exclusive) — DO NOT CHANGE
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")
TRAIN_START = EVAL_START - pd.DateOffset(years=1)
DOWNLOAD_START = TRAIN_START - pd.Timedelta(days=7)  # warm-up for the 168h rolling feature

# Validation = last 2 months before the eval window, carved out of the training year.
# Used for every model comparison; the eval window is only opened once, at the end.
VAL_START = EVAL_START - pd.DateOffset(months=2)

# Environment parameters (same as the instruction notebook)
POSITIONS = [-1, 0, 0.5, 1, 2]
TRADING_FEES = 0.01 / 100  # 0.01% per buy/sell
BORROW_INTEREST_RATE = 0.0003 / 100  # 0.0003% per hourly step
