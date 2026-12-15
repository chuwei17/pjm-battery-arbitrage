"""Build one clean price file: hourly day-ahead prices for PJM DOM, every day normalized to 24 hours.

Input:  $BATTERY_DATA_DIR/da_hrl_lmps_<year>.csv  (from 01_download_prices.py)
Output: $BATTERY_OUT_DIR/prices.npz  with dates (days) and da (days x 24), Eastern time
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import DATA_DIR, OUT_DIR, FIRST_DAY, LAST_DAY  # noqa: E402
from battery.data import read_hourly, hourly_to_days  # noqa: E402

if __name__ == "__main__":
    files = sorted(DATA_DIR.glob("da_hrl_lmps_*.csv"))
    if not files:
        raise SystemExit(f"No da_hrl_lmps_<year>.csv in {DATA_DIR}; run 01_download_prices.py first.")
    s = pd.concat([read_hourly(f) for f in files])
    s = s[~s.index.duplicated()].sort_index()
    dates, da = hourly_to_days(s)
    keep = (dates >= pd.Timestamp(FIRST_DAY)) & (dates <= pd.Timestamp(LAST_DAY))
    dates, da = dates[keep], da[keep]

    gaps = (dates[1:] - dates[:-1]).days
    assert (gaps == 1).all(), f"missing days: {list(dates[1:][gaps != 1])}"
    assert np.isfinite(da).all(), "missing prices"
    print(f"{len(dates)} days, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}, no gaps, no missing values")
    for y in sorted(set(dates.year)):
        m = dates.year == y
        print(f"  {y}: {m.sum()} days | DA mean {da[m].mean():6.1f}, min {da[m].min():7.1f}, max {da[m].max():7.1f} $/MWh")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "prices.npz", dates=dates.values, da=da)
    print("Saved", OUT_DIR / "prices.npz")
