"""ARIMA order selection per hour and year (see battery/arima.py).

Output: $BATTERY_OUT_DIR/arima_orders.csv (year, hour, p, d, q, aicc) and arima_modal_orders.csv
Run time: about 10-15 min on 8 cores.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battery.config import OUT_DIR, YEARS, WINDOW  # noqa: E402
from battery.arima import select_order  # noqa: E402

if __name__ == "__main__":
    z = np.load(OUT_DIR / "prices.npz", allow_pickle=True)
    dates, da = pd.DatetimeIndex(z["dates"]), z["da"]
    jobs = []
    for year in YEARS:
        i0 = dates.get_loc(pd.Timestamp(f"{year}-01-01"))
        jobs += [delayed(select_order)(year, h, da[i0 - WINDOW:i0, h]) for h in range(24)]
    t0 = time.time()
    res = pd.DataFrame(Parallel(n_jobs=-1, verbose=2)(jobs)).sort_values(["year", "hour"])
    print(f"{len(jobs)} searches in {(time.time() - t0) / 60:.1f} min")
    res.to_csv(OUT_DIR / "arima_orders.csv", index=False)
    modal = []
    for year, g in res.groupby("year"):
        (p, d, q), n = Counter(zip(g.p, g.d, g.q)).most_common(1)[0]
        modal.append({"year": year, "p": p, "d": d, "q": q, "hours_with_this_order": n})
        print(f"{year}: modal order {(p, d, q)} ({n} of 24 hours)")
    pd.DataFrame(modal).to_csv(OUT_DIR / "arima_modal_orders.csv", index=False)
