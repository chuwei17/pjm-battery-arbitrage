"""Evaluate the forecasts: plan the battery on the forecast, get paid at the actual day-ahead prices.

For every method and year: profit, share of perfect-foresight profit, RMSE, ranking accuracy, losing days.
Main comparison: the common period 2024-01-01 to 2026-11-23 (SSA starts in 2024). Each method is compared
with SMA30 by the paired daily profit difference and a 95% moving-block bootstrap interval.
Before that, the DP used for planning is checked against the LP on every day (perfect foresight).

Outputs:
  $BATTERY_OUT_DIR/profit_by_day.csv                     (not published)
  results/share_of_pf_by_year.csv, results/common_period.csv, results/vs_sma30.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import OUT_DIR, RESULTS_DIR, COMMON, DAILY_COST  # noqa: E402
from battery.optimize import lp_schedule, realized_profit  # noqa: E402
from battery.metrics import daily_metrics, block_ci, summarize  # noqa: E402

METHODS = ["SMA30", "Yesterday", "LastWeek", "ARIMA_modal", "ARIMA_hourly", "SSA_A", "SSA_B",
           "SSA_A_hindsight", "SSA_B_hindsight"]

if __name__ == "__main__":
    z = np.load(OUT_DIR / "prices.npz", allow_pickle=True)
    dates, da = pd.DatetimeIndex(z["dates"]), z["da"]
    pos = pd.Series(np.arange(len(dates)), index=dates)

    # --- check: DP planning = LP optimum, every day with perfect foresight ---
    pf_dp = realized_profit(da, da)
    pf_lp = np.array([(lambda b, s, e: (s - b) @ p)(*lp_schedule(p)) for p in da]) - DAILY_COST
    gap = np.abs(pf_dp - pf_lp).max()
    print(f"DP vs LP, perfect foresight, {len(da)} days: max profit difference {gap:.2e} $")
    assert gap < 1e-6

    rows = []
    for m in METHODS:
        fc = pd.read_csv(OUT_DIR / f"forecast_{m}.csv", index_col=0, parse_dates=True)
        actual = da[pos[fc.index].to_numpy()]
        profit, sq, rho, cheap, dear = daily_metrics(fc.to_numpy(), actual)
        pf = realized_profit(actual, actual)
        rows.append(pd.DataFrame({"method": m, "date": fc.index, "year": fc.index.year, "profit": profit,
                                  "pf": pf, "sq": sq, "rho": rho, "cheap": cheap, "dear": dear}))
    daily = pd.concat(rows, ignore_index=True)
    daily.to_csv(OUT_DIR / "profit_by_day.csv", index=False)

    by_year = pd.concat({y: summarize(d) for y, d in daily.groupby("year")}, names=["year"]).reset_index()
    share = by_year.pivot(index="method", columns="year", values="share_of_pf").reindex(METHODS)
    common = daily[(daily.date >= COMMON[0]) & (daily.date <= COMMON[1])]
    com = summarize(common).reindex(METHODS)

    base = common[common.method == "SMA30"].set_index("date").profit
    vs = []
    for m in METHODS[1:]:
        diff = (common[common.method == m].set_index("date").profit - base).dropna().to_numpy()
        lo, hi = block_ci(diff)
        vs.append({"method": m, "mean_diff_per_day": diff.mean(), "ci95_low": lo, "ci95_high": hi,
                   "better_on_share_of_days": (diff > 0).mean()})
    vs = pd.DataFrame(vs)

    pd.set_option("display.width", 200)
    print("\nShare of perfect-foresight profit by year:\n" + share.round(3).to_string())
    print(f"\nCommon period {COMMON[0]} to {COMMON[1]} (hindsight rows are not achievable):")
    cols = ["days", "profit", "share_of_pf", "rmse", "rank_corr", "cheap4_hit", "dear4_hit", "loss_days", "worst_day"]
    print(com[cols].round(3).to_string())
    print("\nDifference vs SMA30, $/day:\n" + vs.round(2).to_string(index=False))

    RESULTS_DIR.mkdir(exist_ok=True)
    share.round(4).to_csv(RESULTS_DIR / "share_of_pf_by_year.csv")
    com[cols].round(4).to_csv(RESULTS_DIR / "common_period.csv")
    vs.round(3).to_csv(RESULTS_DIR / "vs_sma30.csv", index=False)
    print("\nSaved to", RESULTS_DIR)
