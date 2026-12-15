"""Singular spectrum analysis (SSA) with recurrent forecasting (Golyandina et al.).

  1. Embedding: trajectory matrix X (L x K), K = N - L + 1, column j = y[j : j + L].
  2. Decomposition: eigenvectors U of X X^T (equivalent to the SVD of X), largest first.
  3. Grouping: keep the first r components as the signal.
  4. Diagonal averaging: rank-r matrix -> reconstructed (denoised) series.
  5. Recurrent forecast: pi = last row of U_r, nu2 = |pi|^2, R = U_r[:-1] pi / (1 - nu2);
     next value = R . (last L-1 values of the reconstructed series); repeat for more steps,
     feeding each forecast back in.

Two exact speed-ups: one decomposition per (series, L) gives the forecasts for ALL r at once, and only
the last L-1 reconstructed values are needed, so only that block is diagonal-averaged.
"""
import numpy as np
import scipy.sparse as sp

L_GRID = list(range(24, 66))          # window lengths searched (as in Fiori Maccioni et al., 2025)
R_GRID = list(range(3, 15))           # numbers of components searched

_TAIL_CACHE = {}


def _tail_matrix(L):
    """Sparse matrix that diagonal-averages an L x (L-1) block (the last L-1 columns of the
    trajectory matrix) into the last L-1 points of the series."""
    if L not in _TAIL_CACHE:
        i, jj = np.meshgrid(np.arange(L), np.arange(L - 1), indexing="ij")
        s = (i + jj).ravel()                           # anti-diagonal index of each block element
        keep = s >= L - 1                              # anti-diagonals that are complete in the block
        rows = np.arange(L * (L - 1))[keep]
        cols = s[keep] - (L - 1)                       # 0 .. L-2 = the last L-1 time points
        counts = np.bincount(cols, minlength=L - 1)
        _TAIL_CACHE[L] = sp.csr_matrix((1.0 / counts[cols], (rows, cols)), shape=(L * (L - 1), L - 1))
    return _TAIL_CACHE[L]


def ssa_forecast(y, L, r_list=R_GRID, steps=1):
    """Recurrent SSA forecasts of `steps` values after y, for every r in r_list.
    Returns an array (len(r_list), steps); NaN where the recurrence is undefined (nu2 >= 1)."""
    y = np.asarray(y, dtype=float)
    N = len(y); Kc = N - L + 1; rmax = max(r_list)
    X = np.lib.stride_tricks.sliding_window_view(y, L).T          # L x K
    _, U = np.linalg.eigh(X @ X.T)                                 # ascending eigenvalues
    U = U[:, ::-1][:, :rmax]                                        # largest first
    C = U.T @ X[:, Kc - (L - 1):]                                   # rmax x (L-1)
    W = (U.T[:, :, None] * C[:, None, :]).reshape(rmax, -1)         # each component's block
    tail = np.cumsum(W @ _tail_matrix(L), axis=0)                   # rank-r reconstructed tail, r = 1..rmax
    pi = U[-1, :]
    nu2 = np.cumsum(pi ** 2)
    Rk = np.cumsum(U[:-1, :] * pi[None, :], axis=1)
    idx = np.array(r_list) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        R = (Rk[:, idx] / (1.0 - nu2[idx])[None, :]).T
    Z = tail[idx].copy()
    out = np.empty((len(idx), steps))
    for k in range(steps):
        f = np.sum(R * Z, axis=1)
        out[:, k] = f
        Z = np.concatenate([Z[:, 1:], f[:, None]], axis=1)          # feed the forecast back in
    out[nu2[idx] >= 1.0, :] = np.nan
    return out


def ssa_reconstruct_full(y, L, r):
    """Textbook reconstruction of the whole series (used only in tests)."""
    y = np.asarray(y, dtype=float); N = len(y); Kc = N - L + 1
    X = np.lib.stride_tricks.sliding_window_view(y, L).T
    Uf, s, Vt = np.linalg.svd(X, full_matrices=False)
    Xr = (Uf[:, :r] * s[:r]) @ Vt[:r]
    rec = np.zeros(N); cnt = np.zeros(N)
    for i in range(L):
        rec[i:i + Kc] += Xr[i]; cnt[i:i + Kc] += 1
    return rec / cnt


def forecast_day(prices, i, layout, window_days=365):
    """Forecast of day i (24 values) for every (L, r): array (len(L_GRID), len(R_GRID), 24).
    Uses only days before i.
      layout A: 24 daily series (one per hour), one step ahead = tomorrow
      layout B: one hourly series, 24 steps ahead, chaining its own forecasts
    """
    out = np.full((len(L_GRID), len(R_GRID), 24), np.nan)
    flat = prices.ravel()
    for a, L in enumerate(L_GRID):
        if layout == "A":
            for h in range(24):
                out[a, :, h] = ssa_forecast(prices[i - window_days:i, h], L)[:, 0]
        elif layout == "B":
            out[a] = ssa_forecast(flat[(i - window_days) * 24:i * 24], L, steps=24)
        else:
            raise ValueError(layout)
    return out
