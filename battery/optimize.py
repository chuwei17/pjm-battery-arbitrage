"""Daily battery dispatch.

The problem is a linear program (LP). For one day with hourly prices p_t (t = 1..T):

    maximize    sum_t p_t (s_t - b_t)                     (revenue; b = buy/charge, s = sell/discharge)
    subject to  e_t = e_{t-1} + b_t - s_t                 (state of charge, e_0 = 0)
                s_t <= e_{t-1}                            (cannot sell energy not yet stored)
                0 <= b_t, s_t <= K,   0 <= e_t <= Q

`lp_schedule` solves it with HiGHS (scipy.optimize.linprog). `dp_schedule` solves the same problem by
dynamic programming over integer states of charge 0, 1, ..., Q/K. With integer Q/K and no losses the
LP has an integral optimum (the constraint matrix is an interval matrix, hence totally unimodular), so
the two give the same profit; tests/test_optimize.py checks this. The DP is vectorized over many days
and many candidate forecasts, which is what makes the hindsight grid search in scripts/04 affordable.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .config import Q, K, DAILY_COST

NE = int(round(Q / K)) + 1     # number of DP states


def lp_schedule(p, q=Q, k=K, e0=0.0):
    """Solve the daily LP for prices p. Returns (buy, sell, state_of_charge), each of length T."""
    p = np.asarray(p, dtype=float)
    T = len(p)
    I = sp.eye(T, format="csr")
    Lm = sp.eye(T, k=-1, format="csr")                     # shift: row t picks e_{t-1}
    Z = sp.csr_matrix((T, T))
    # variables x = [b (T), s (T), e (T)]
    A_eq = sp.hstack([-I, I, I - Lm])                       # e_t - e_{t-1} - b_t + s_t = 0
    b_eq = np.zeros(T); b_eq[0] = e0
    A_ub = sp.hstack([Z, I, -Lm])                           # s_t - e_{t-1} <= 0
    b_ub = np.zeros(T); b_ub[0] = e0
    c = np.concatenate([p, -p, np.zeros(T)])                # linprog minimizes cost = -revenue
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, k)] * (2 * T) + [(0, q)] * T, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x[:T], res.x[T:2 * T], res.x[2 * T:]


def dp_schedule(F):
    """Exact DP for many price vectors at once.

    F: array (n, T) of prices (forecasts) used to PLAN. Returns net discharge (n, T) in units of K,
    with values -1 (charge), 0, +1 (discharge). Each day starts with an empty battery (e_0 = 0).
    """
    F = np.atleast_2d(np.asarray(F, dtype=float))
    n, T = F.shape
    V = np.zeros((n, NE))
    best = np.zeros((T, n, NE), dtype=np.int8)
    for h in range(T - 1, -1, -1):                          # backward induction
        cand = np.full((3, n, NE), -np.inf)
        cand[1] = V                                         # idle
        cand[0, :, :-1] = -F[:, h, None] + V[:, 1:]         # charge one step
        cand[2, :, 1:] = F[:, h, None] + V[:, :-1]          # discharge one step
        best[h] = (np.argmax(cand, axis=0) - 1).astype(np.int8)
        V = np.max(cand, axis=0)
    net = np.zeros((n, T)); e = np.zeros(n, dtype=int)
    for h in range(T):                                      # forward pass from an empty battery
        a = best[h, np.arange(n), e]
        net[:, h] = a; e = e - a
    return net * K


def realized_profit(plan_prices, actual_prices):
    """Plan on `plan_prices` (n, 24), get paid at `actual_prices` (n, 24); minus the daily cost.
    Plan with the actual prices themselves to get perfect foresight."""
    net = dp_schedule(plan_prices)
    return (net * np.atleast_2d(actual_prices)).sum(axis=1) - DAILY_COST
