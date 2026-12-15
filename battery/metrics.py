"""Evaluation of a forecast by the profit it earns, plus accuracy and ranking measures."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .optimize import realized_profit


def daily_metrics(fc, actual):
    """Per day: profit, squared error, rank correlation, cheap-4 and dear-4 hit rates.
      rank_corr   Spearman correlation between forecast and actual hourly prices
      cheap4_hit  share of the 4 cheapest actual hours that are among the forecast's 4 cheapest
      dear4_hit   the same for the 4 most expensive hours
    """
    profit = realized_profit(fc, actual)
    sq = ((fc - actual) ** 2).mean(axis=1)
    rf, ra = rankdata(fc, axis=1), rankdata(actual, axis=1)
    rho = np.array([np.corrcoef(x, y)[0, 1] for x, y in zip(rf, ra)])
    cf, ca = np.argsort(fc, axis=1), np.argsort(actual, axis=1)
    cheap = np.array([len(set(a[:4]) & set(b[:4])) / 4 for a, b in zip(cf, ca)])
    dear = np.array([len(set(a[-4:]) & set(b[-4:])) / 4 for a, b in zip(cf, ca)])
    return profit, sq, rho, cheap, dear


def block_ci(x, n_boot=5000, block=7, seed=0):
    """95% moving-block bootstrap interval for the mean of a daily series (blocks of one week)."""
    rng = np.random.default_rng(seed); x = np.asarray(x); n = len(x); nb = int(np.ceil(n / block))
    m = np.array([np.concatenate([x[s:s + block] for s in rng.integers(0, n - block + 1, nb)])[:n].mean()
                  for _ in range(n_boot)])
    return np.percentile(m, [2.5, 97.5])


def summarize(df):
    g = df.groupby("method")
    out = pd.DataFrame({"days": g.size(), "profit": g.profit.sum(), "pf": g.pf.sum(),
                        "rmse": np.sqrt(g.sq.mean()), "rank_corr": g.rho.mean(),
                        "cheap4_hit": g.cheap.mean(), "dear4_hit": g.dear.mean(),
                        "loss_days": g.profit.apply(lambda x: int((x < 0).sum())), "worst_day": g.profit.min()})
    out["share_of_pf"] = out.profit / out.pf
    return out
