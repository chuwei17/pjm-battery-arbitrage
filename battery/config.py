"""Settings shared by all scripts.

Paths come from environment variables so that nothing machine-specific is in the code:
  BATTERY_DATA_DIR  raw PJM downloads   (default: ./data, git-ignored)
  BATTERY_OUT_DIR   intermediate files  (default: ./outputs, git-ignored)
Summary tables and figures that are safe to publish are written to ./results and ./figures.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("BATTERY_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("BATTERY_OUT_DIR", ROOT / "outputs"))
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Market and node
PNODE_ID = 34964545            # PJM Dominion (DOM) zone
TZ = "America/New_York"
FIRST_DAY, LAST_DAY = "2022-01-01", "2026-11-23"
YEARS = [2023, 2024, 2025, 2026]            # evaluation years (2022 is history only)
SSA_EVAL_YEARS = [2024, 2025, 2026]         # SSA is tuned on the previous year, so it starts in 2024
COMMON = ("2024-01-01", "2026-11-23")       # period in which every method has forecasts

# Battery: 1 MW / 4 MWh, no losses, degradation-type cost BETA per MWh of capacity per hour
Q = 4.0                        # energy capacity, MWh
K = 1.0                        # power limit, MW (MWh per hour)
BETA = 0.03                    # $/MWh/h
DAILY_COST = BETA * Q * 24     # $ per day

WINDOW = 365                   # training window (days) for ARIMA and SSA
