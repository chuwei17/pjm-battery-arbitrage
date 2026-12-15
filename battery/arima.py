"""ARIMA forecasts of each hour's daily price series.

Order selection per hour and year (as R's auto.arima, but exhaustive): d from repeated KPSS tests
(5% level, at most 2 differences); p, q in 0..7 by lowest AICc; a constant only when d = 0. The data are
the 365 daily prices of that hour before 1 January of the year in which the order is used.
Forecasts: coefficients re-fitted every day on the previous 365 days, one step ahead.
"""
import warnings
import numpy as np

MAX_PQ, MAX_D = 7, 2


def n_diffs(y, alpha=0.05, max_d=MAX_D):
    from statsmodels.tsa.stattools import kpss
    d = 0
    while d < max_d:
        try:
            p = kpss(y, regression="c", nlags="auto")[1]
        except Exception:
            break
        if p >= alpha:
            break
        y = np.diff(y); d += 1
    return d


def aicc(y, order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    try:
        r = SARIMAX(y, order=order, trend="c" if order[1] == 0 else "n").fit(disp=False, maxiter=200)
        return r.aicc if np.isfinite(r.aicc) else np.inf
    except Exception:
        return np.inf


def select_order(year, h, y):
    warnings.filterwarnings("ignore")
    d = n_diffs(y)
    best = (np.inf, (0, d, 0))
    for p in range(MAX_PQ + 1):
        for q in range(MAX_PQ + 1):
            v = aicc(y, (p, d, q))
            if v < best[0]:
                best = (v, (p, d, q))
    return {"year": year, "hour": h, "p": best[1][0], "d": best[1][1], "q": best[1][2], "aicc": best[0]}


def forecast_hour(prices_h, day_idx, order, window=365):
    """One-step forecasts of the daily series prices_h for the days in day_idx (refit daily).
    Falls back to yesterday's price if a fit fails; returns (forecasts, number of fallbacks)."""
    warnings.filterwarnings("ignore")
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    trend = "c" if order[1] == 0 else "n"
    out = np.empty(len(day_idx)); prev = None; n_fail = 0
    for k, i in enumerate(day_idx):
        model = SARIMAX(prices_h[i - window:i], order=order, trend=trend)
        try:
            res = model.fit(disp=False, start_params=prev, maxiter=200)
            f = float(res.forecast(1)[0])
            if not np.isfinite(f):
                raise ValueError
            prev = res.params
        except Exception:
            try:
                res = model.fit(disp=False, maxiter=200); f = float(res.forecast(1)[0]); prev = res.params
            except Exception:
                f = prices_h[i - 1]; prev = None; n_fail += 1
        out[k] = f
    return out, n_fail
