import numpy as np

from battery.ssa import ssa_forecast, ssa_reconstruct_full, _tail_matrix


def test_tail_reconstruction_matches_textbook():
    y = np.random.default_rng(0).normal(size=400).cumsum()
    for L in (24, 40, 65):
        for r in (3, 7, 14):
            N = len(y); Kc = N - L + 1
            X = np.lib.stride_tricks.sliding_window_view(y, L).T
            _, U = np.linalg.eigh(X @ X.T); U = U[:, ::-1][:, :r]
            W = (U.T[:, :, None] * (U.T @ X[:, Kc - (L - 1):])[:, None, :]).reshape(r, -1)
            fast = (W @ _tail_matrix(L)).sum(axis=0)
            assert np.abs(ssa_reconstruct_full(y, L, r)[-(L - 1):] - fast).max() < 1e-8


def test_rank6_signal_is_forecast_exactly():
    # linear trend (rank 2) + two sine waves (rank 2 each) = rank 6
    def sig(t):
        return 0.05 * t + 3 * np.sin(2 * np.pi * t / 24) + 1.5 * np.sin(2 * np.pi * t / 7 + 1.0)
    t = np.arange(500)
    f = ssa_forecast(sig(t), 48, r_list=[5, 6], steps=24)
    truth = sig(500 + np.arange(24))
    assert np.abs(f[1] - truth).max() < 1e-6        # r = 6: exact
    assert np.abs(f[0] - truth).max() > 1e-2        # r = 5: too few components
