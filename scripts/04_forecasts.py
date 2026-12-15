"""Day-ahead price forecasts for every day of the evaluation years. Each forecast uses only prices
from before the forecast day.

  SMA30          mean of the same hour over the previous 30 days
  Yesterday      tomorrow = today's prices
  LastWeek       tomorrow = the same weekday one week earlier
  ARIMA_modal    24 daily series (one per hour); one order for all hours = that year's modal order
  ARIMA_hourly   same, but each hour has its own order (03_arima_orders.py)
  SSA_A, SSA_B   SSA layouts A and B (battery/ssa.py); (L, r) = lowest RMSE over the PREVIOUS year
  SSA_A_hindsight, SSA_B_hindsight
                 each day, the (L, r) whose plan earns the most at THAT day's actual prices. This uses
                 the delivery day's prices and is not achievable; it is the upper bound that explains
                 the 97-98% of perfect foresight reported for SSA in the literature.

Output: $BATTERY_OUT_DIR/forecast_<method>.csv (date x 24 hours), ssa_selected_params.csv, cache/
Run time: ~30-40 min on 8 cores (ARIMA_hourly is the slowest part). Steps that are done are skipped.
Usage:  python scripts/04_forecasts.py [baselines] [ssa] [arima]     (default: all three)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import OUT_DIR, YEARS, SSA_EVAL_YEARS, LAST_DAY, WINDOW  # noqa: E402
from battery import ssa  # noqa: E402
from battery.arima import forecast_hour  # noqa: E402
from battery.optimize import dp_schedule  # noqa: E402

CHUNK_DAYS = 15


def save(name, dates, fc):
    pd.DataFrame(fc, index=dates, columns=[f"h{h}" for h in range(24)]).to_csv(OUT_DIR / f"forecast_{name}.csv")


def ssa_chunk(da, idx, layout):
    return np.stack([ssa.forecast_day(da, i, layout, WINDOW) for i in idx]).astype(np.float32)


def ssa_grid(dates, da, layout, year):
    """Forecasts of every day of `year` for every (L, r); cached because they take long."""
    path = OUT_DIR / "cache" / f"ssa_grid_{layout}_{year}.npy"
    if path.exists():
        return np.load(path)
    idx = np.where((dates.year == year) & (dates <= pd.Timestamp(LAST_DAY)))[0]
    chunks = [idx[k:k + CHUNK_DAYS] for k in range(0, len(idx), CHUNK_DAYS)]
    t0 = time.time()
    g = np.concatenate(Parallel(n_jobs=-1)(delayed(ssa_chunk)(da, c, layout) for c in chunks))
    path.parent.mkdir(parents=True, exist_ok=True); np.save(path, g)
    print(f"  SSA grid {layout} {year}: {len(idx)} days in {(time.time() - t0) / 60:.1f} min", flush=True)
    return g


def run_baselines(dates, da, ev):
    save("SMA30", dates[ev], np.array([da[i - 30:i].mean(axis=0) for i in ev]))
    save("Yesterday", dates[ev], da[ev - 1])
    save("LastWeek", dates[ev], da[ev - 7])
    print("Baselines saved")


def run_ssa(dates, da):
    sel_rows = []
    for layout in ["A", "B"]:
        grids, rmse = {}, {}
        for year in YEARS:
            g = ssa_grid(dates, da, layout, year)
            actual = da[(dates.year == year) & (dates <= pd.Timestamp(LAST_DAY))]
            err = np.sqrt(np.nanmean((g - actual[:, None, None, :]) ** 2, axis=(0, 3)))
            err[np.isnan(g).any(axis=(0, 3))] = np.inf       # (L, r) undefined on some day: not eligible
            grids[year], rmse[year] = g, err
        honest, hind, hd = [], [], []
        for year in SSA_EVAL_YEARS:
            g = grids[year].astype(float)
            idx = np.where((dates.year == year) & (dates <= pd.Timestamp(LAST_DAY)))[0]
            actual = da[idx]
            sma = np.array([da[i - 30:i].mean(axis=0) for i in idx])
            a, b = np.unravel_index(np.argmin(rmse[year - 1]), rmse[year - 1].shape)   # tuned on year - 1
            fc = g[:, a, b, :]
            n_nan = int(np.isnan(fc).sum())
            honest.append(np.where(np.isnan(fc), sma, fc))
            sel_rows.append({"layout": layout, "year": year, "L": ssa.L_GRID[a], "r": ssa.R_GRID[b],
                             "tuned_on": year - 1, "tuning_rmse": float(rmse[year - 1][a, b]),
                             "undefined_values_replaced_by_SMA": n_nan})
            # hindsight upper bound: per day, the (L, r) whose plan earns most at that day's actual prices
            flat = g.reshape(len(idx), -1, 24)
            best = np.empty((len(idx), 24))
            for d in range(len(idx)):
                ok = ~np.isnan(flat[d]).any(axis=1)
                best[d] = flat[d, ok][np.argmax(dp_schedule(flat[d, ok]) @ actual[d])]
            hind.append(best); hd.append(dates[idx])
            print(f"  SSA {layout} {year}: (L, r) = ({ssa.L_GRID[a]}, {ssa.R_GRID[b]}), tuned on {year - 1}", flush=True)
        dd = hd[0].append(hd[1:])
        save(f"SSA_{layout}", dd, np.vstack(honest))
        save(f"SSA_{layout}_hindsight", dd, np.vstack(hind))
    pd.DataFrame(sel_rows).to_csv(OUT_DIR / "ssa_selected_params.csv", index=False)


def run_arima(dates, da, ev):
    orders = pd.read_csv(OUT_DIR / "arima_orders.csv")
    modal = pd.read_csv(OUT_DIR / "arima_modal_orders.csv").set_index("year")
    for variant in ["ARIMA_modal", "ARIMA_hourly"]:
        if (OUT_DIR / f"forecast_{variant}.csv").exists():
            print(f"{variant}: already done"); continue
        t0 = time.time(); jobs, keys = [], []
        for year in YEARS:
            idx = ev[dates[ev].year == year]
            for h in range(24):
                if variant == "ARIMA_modal":
                    o = tuple(int(x) for x in modal.loc[year, ["p", "d", "q"]])
                else:
                    r = orders[(orders.year == year) & (orders.hour == h)].iloc[0]
                    o = (int(r.p), int(r.d), int(r.q))
                jobs.append(delayed(forecast_hour)(da[:, h], idx, o, WINDOW)); keys.append((h, idx))
        fc = np.full((len(ev), 24), np.nan); fails = 0
        for (h, idx), (f, nf) in zip(keys, Parallel(n_jobs=-1)(jobs)):
            fc[np.searchsorted(ev, idx), h] = f; fails += nf
        save(variant, dates[ev], fc)
        print(f"{variant}: {(time.time() - t0) / 60:.1f} min, failed fits {fails}", flush=True)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["baselines", "ssa", "arima"]
    z = np.load(OUT_DIR / "prices.npz", allow_pickle=True)
    dates, da = pd.DatetimeIndex(z["dates"]), z["da"]
    ev = np.where((dates >= pd.Timestamp(f"{YEARS[0]}-01-01")) & (dates <= pd.Timestamp(LAST_DAY)))[0]
    if "baselines" in steps:
        run_baselines(dates, da, ev)
    if "ssa" in steps:
        run_ssa(dates, da)
    if "arima" in steps:
        run_arima(dates, da, ev)
