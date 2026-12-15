"""Figure for the README, from the published summary tables in results/ only.

  (a) share of perfect-foresight profit, common period 2024-01 to 2026-11
  (b) mean daily profit difference vs SMA30 with 95% block-bootstrap intervals
Output: figures/forecast_comparison.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import RESULTS_DIR, FIGURES_DIR  # noqa: E402

LABELS = {"SMA30": "SMA, 30 days", "Yesterday": "Yesterday", "LastWeek": "Same day last week",
          "ARIMA_modal": "ARIMA (one order)", "ARIMA_hourly": "ARIMA (order per hour)",
          "SSA_A": "SSA, layout A", "SSA_B": "SSA, layout B",
          "SSA_A_hindsight": "SSA A, hindsight (L, r)", "SSA_B_hindsight": "SSA B, hindsight (L, r)"}
BLUE, DARK, GREY = "#7A93AC", "#3E5568", "#B9B4AB"

if __name__ == "__main__":
    com = pd.read_csv(RESULTS_DIR / "common_period.csv", index_col=0)
    vs = pd.read_csv(RESULTS_DIR / "vs_sma30.csv").set_index("method")
    order = list(com.index)[::-1]
    hind = [m.endswith("hindsight") for m in order]

    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})

    ax = axes[0]
    share = com.loc[order, "share_of_pf"] * 100
    colors = [GREY if h else (DARK if m == "SMA30" else BLUE) for m, h in zip(order, hind)]
    bars = ax.barh(range(len(order)), share, color=colors, height=0.65,
                   hatch=["///" if h else "" for h in hind], edgecolor="white", linewidth=0.5)
    for k, v in enumerate(share):
        ax.text(v + 0.4, k, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlim(60, 102)
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order])
    ax.set_xlabel("Share of perfect-foresight profit (%)")
    ax.set_title("(a) Profit captured, Jan 2024 – Nov 2026", loc="left", fontsize=10)

    ax = axes[1]
    for k, m in enumerate(order):
        if m == "SMA30":
            continue
        r = vs.loc[m]
        c = GREY if m.endswith("hindsight") else BLUE
        ax.plot([r.ci95_low, r.ci95_high], [k, k], color=c, lw=1.5)
        ax.plot(r.mean_diff_per_day, k, "o", color=DARK if not m.endswith("hindsight") else "#8A8478", ms=5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Daily profit vs SMA30 ($/day, 95% CI)")
    ax.set_title("(b) Paired difference with SMA30", loc="left", fontsize=10)
    ax.tick_params(left=False)

    fig.text(0.01, -0.06, "1 MW / 4 MWh battery, PJM Dominion day-ahead market, planned on each forecast and paid at "
             "actual prices. Hatched/grey: (L, r) chosen with the delivery day's prices (not achievable).",
             fontsize=8, color="#555555")
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "forecast_comparison.png", dpi=200, bbox_inches="tight")
    print("Saved", FIGURES_DIR / "forecast_comparison.png")
