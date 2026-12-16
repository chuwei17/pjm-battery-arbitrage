"""README illustration: what the battery does on one real day.

The battery plans on the 30-day moving-average forecast (the best simple method here) and is paid at the
actual day-ahead prices; the plan is the LP optimum (battery/optimize.py). Perfect foresight = the LP planned on
the actual prices. Reads $BATTERY_OUT_DIR/prices.npz (02_build_prices.py).
Output: figures/example_day.png
Usage:  python scripts/07_example_day.py [YYYY-MM-DD]      (default 2025-03-13, a day with median profit)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import OUT_DIR, FIGURES_DIR, Q, DAILY_COST  # noqa: E402
from battery.optimize import lp_schedule  # noqa: E402

DAY = sys.argv[1] if len(sys.argv) > 1 else "2025-03-13"

if __name__ == "__main__":
    z = np.load(OUT_DIR / "prices.npz")
    dates, da = pd.DatetimeIndex(z["dates"]), z["da"]
    i = dates.get_loc(pd.Timestamp(DAY))
    actual, forecast = da[i], da[i - 30:i].mean(axis=0)            # SMA30 uses only the 30 days before
    b, s, e = lp_schedule(forecast)                                 # plan on the forecast
    net = np.round(s - b, 6)
    profit = net @ actual - DAILY_COST                              # paid at actual prices
    bp, sp, _ = lp_schedule(actual)
    pf = (sp - bp) @ actual - DAILY_COST

    h = np.arange(24)
    BLUE, DARK, SAND, GREY = "#7A93AC", "#3E5568", "#C4935E", "#8A7F72"
    plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.18})
    for t in h:
        if net[t]:
            ax.axvspan(t - 0.5, t + 0.5, color=BLUE if net[t] < 0 else SAND, alpha=0.3, lw=0)
    ax.step(h, actual, where="mid", color=DARK, lw=1.8)
    ax.step(h, forecast, where="mid", color=GREY, lw=1.3, ls="--")
    ax.set_ylabel("Day-ahead price ($/MWh)")
    ax.set_title(f"(a) PJM Dominion zone, {pd.Timestamp(DAY):%a %d %b %Y}: plan made on the forecast", loc="left", fontsize=11)
    ax.legend(handles=[plt.Line2D([], [], color=DARK, lw=1.8, label="actual day-ahead price"),
                       plt.Line2D([], [], color=GREY, lw=1.3, ls="--", label="forecast: 30-day average of each hour"),
                       Patch(color=BLUE, alpha=0.35, label="charge (buy)"), Patch(color=SAND, alpha=0.4, label="discharge (sell)")],
              frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_ylim(top=actual.max() * 1.35)

    bx.bar(h, np.minimum(net, 0), color=BLUE, width=0.8, label="charge (MW)")
    bx.bar(h, np.maximum(net, 0), color=SAND, width=0.8, label="discharge (MW)")
    bx.plot(h, e, color=GREY, lw=1.8, marker="o", ms=3, label="energy stored, end of hour (MWh)")
    bx.axhline(0, color="black", lw=0.7)
    bx.set_ylim(-1.5, Q + 1.6)
    bx.set_xticks(range(0, 24, 3), [f"{t:02d}:00" for t in range(0, 24, 3)])
    bx.set_xlabel("Hour beginning (Eastern time)")
    bx.set_title(f"(b) 1 MW / {Q:g} MWh battery: profit \\${profit:.0f} at actual prices, "
                 f"vs \\${pf:.0f} with perfect foresight ({profit / pf:.0%})", loc="left", fontsize=11)
    bx.legend(frameon=False, fontsize=9, loc="upper center", ncol=3)
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / "example_day.png", dpi=200, bbox_inches="tight")
    print(f"{DAY}: net discharge {net.astype(int).tolist()}; profit {profit:.1f}, perfect foresight {pf:.1f}")
    print("Saved", FIGURES_DIR / "example_day.png")
