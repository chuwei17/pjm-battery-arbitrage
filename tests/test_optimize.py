import numpy as np

from battery.optimize import lp_schedule, dp_schedule
from battery.config import Q, K


def lp_revenue(p):
    b, s, e = lp_schedule(p)
    return (s - b) @ p, b, s, e


def test_lp_equals_dp_on_random_days():
    rng = np.random.default_rng(1)
    prices = np.vstack([rng.normal(50, 20, 24), rng.lognormal(3.5, 0.8, (200, 24))])
    dp = (dp_schedule(prices) * prices).sum(axis=1)
    lp = np.array([lp_revenue(p)[0] for p in prices])
    assert np.allclose(dp, lp, atol=1e-6)


def test_lp_respects_limits():
    rng = np.random.default_rng(2)
    _, b, s, e = lp_revenue(rng.normal(40, 15, 24))
    assert (b <= K + 1e-9).all() and (s <= K + 1e-9).all()
    assert (e >= -1e-9).all() and (e <= Q + 1e-9).all()
    assert np.allclose(np.cumsum(b - s), e)


def test_two_price_day():
    # 4 cheap hours then 4 dear hours: buy 4 MWh at 10, sell at 50 -> revenue 160
    p = np.array([10.0] * 4 + [50.0] * 4 + [30.0] * 16)
    assert np.isclose(lp_revenue(p)[0], 160.0)
    assert np.isclose((dp_schedule(p) * p).sum(), 160.0)


def test_flat_prices_do_nothing():
    assert np.isclose(lp_revenue(np.full(24, 42.0))[0], 0.0)
