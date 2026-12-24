import numpy as np
import pytest

from rfdropo import discount_schedule, discount_weights, horizon_schedule


def test_horizon_starts_at_one_and_grows_to_episode_length():
    K, n = 100, 50
    horizons = [horizon_schedule(i, K, n) for i in range(K)]
    assert horizons[0] == 1
    assert all(a <= b for a, b in zip(horizons, horizons[1:]))
    assert horizons[-1] <= n
    assert horizons[-1] >= n - 1


def test_horizon_is_90_percent_at_half_budget():
    M, T = 100, 1000
    assert horizon_schedule(M // 2, M, T) == int(0.9 * T)


def test_horizon_alpha_controls_growth_rate():
    K, n = 100, 50
    assert horizon_schedule(10, K, n, alpha=2.0) > horizon_schedule(10, K, n, alpha=1.0)


def test_discount_schedule_goes_from_gamma_min_towards_one():
    K = 100
    gammas = [discount_schedule(i, K, gamma_min=0.9) for i in range(K)]
    assert gammas[0] == pytest.approx(0.9)
    assert all(0.9 <= g <= 1.0 for g in gammas)
    assert all(a <= b for a, b in zip(gammas, gammas[1:]))


def test_discount_schedule_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        discount_schedule(0, 0)
    with pytest.raises(ValueError):
        discount_schedule(-1, 10)


def test_discount_weights():
    w = discount_weights(4, 0.5)
    np.testing.assert_allclose(w, [1, 0.5, 0.25, 0.125])
    w = discount_weights(4, 0.5, normalize=True)
    assert w.mean() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        discount_weights(0, 0.5)


def test_normalization_roundtrip_and_matches_rfdropo():
    from rfdropo import RFDROPO, denormalize_phi, normalize_phi
    from rfdropo.toy import ToyMassSpringDamperVecEnv

    env = ToyMassSpringDamperVecEnv()
    lo, hi = env.get_task_search_bounds()
    for logstdevs in (True, False):
        dropo = RFDROPO(env, seed=0)
        dropo._build_search_space(normalize=True, logstdevs=logstdevs)
        norm = [1.3, 2.1, 3.7, 0.4]
        expected = dropo._denormalize_bounds(norm)
        got = denormalize_phi(norm, lo, hi, logstdevs=logstdevs)
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(normalize_phi(got, lo, hi, logstdevs=logstdevs), norm, atol=1e-9)
