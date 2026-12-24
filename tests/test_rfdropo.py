import os

import numpy as np
import pytest

from rfdropo import RFDROPO
from rfdropo.toy import ToyMassSpringDamperVecEnv, collect_trajectory

TRUE_TASK = (1.2, 0.4)


def make_rfdropo(now=4, n_steps=30, **kwargs):
    env = ToyMassSpringDamperVecEnv(num_envs=now)
    rf = RFDROPO(env, seed=0, **kwargs)
    rf.set_offline_dataset(collect_trajectory(task=TRUE_TASK, n_steps=n_steps), n=1)
    return rf


def run(rf, budget=80, now=4, **kwargs):
    defaults = dict(budget=budget, epsilon=1e-5, sample_size=20, now=now)
    defaults.update(kwargs)
    return rf.optimize_dynamics_distribution_resetfree(**defaults)


def test_recovers_toy_dynamics():
    np.random.seed(0)
    rf = make_rfdropo()
    best_phi, score, mse, elapsed = run(rf, budget=480)
    means = rf.get_means(best_phi)
    np.testing.assert_allclose(means, TRUE_TASK, rtol=0.1)
    assert np.isfinite(score)
    assert mse < 1e-3
    assert elapsed >= 0


def test_runs_without_wandb_and_run_path():
    np.random.seed(0)
    rf = make_rfdropo()
    best_phi, _, _, _ = run(rf)
    assert len(best_phi) == 4
    assert all(np.isfinite(best_phi))


def test_schedules():
    for schedule in ("none", "horizon", "discount", "horizon_discount"):
        np.random.seed(0)
        rf = make_rfdropo(schedule=schedule)
        best_phi, score, _, _ = run(rf, budget=16)
        assert np.isfinite(score)


def test_no_scheduling_uses_whole_trajectory(tmp_path):
    np.random.seed(0)
    run(make_rfdropo(schedule="none"), budget=16, run_path=str(tmp_path))
    np.testing.assert_array_equal(np.load(tmp_path / "horizon_history.npy"), [30, 30])


def test_default_uses_horizon_scheduling(tmp_path):
    np.random.seed(0)
    rf = make_rfdropo()
    assert rf.schedule == "horizon" and rf.alpha == 1.0
    run(rf, budget=16, run_path=str(tmp_path))
    # M = 2 iterations (CMA popsize 8), T = 30: tau(0) = 1, tau(1) = 0.9 * 30
    np.testing.assert_array_equal(np.load(tmp_path / "horizon_history.npy"), [1, 27])


def test_writes_outputs_and_checkpoint(tmp_path):
    np.random.seed(0)
    rf = make_rfdropo()
    run(rf, budget=16, run_path=str(tmp_path), output_prefix="pre_")
    for name in ("pre_best_phi.npy", "pre_losses.npy", "pre_MSEs.npy", "pre_optim_samples.pkl",
                 "pre_rf_dropo_checkpoint.pkl", "RF-DROPO_output.txt"):
        assert (tmp_path / name).exists(), name


def test_resume_from_checkpoint_matches_uninterrupted_run(tmp_path):
    budget = 48  # 6 CMA iterations with popsize 8

    os.makedirs(tmp_path / "full")
    np.random.seed(0)
    full_phi, full_score, _, _ = run(make_rfdropo(), budget=budget, run_path=str(tmp_path / "full"))

    # Interrupted run: stop after 3 iterations, then resume from its checkpoint.
    os.makedirs(tmp_path / "part")
    np.random.seed(0)
    rf = make_rfdropo()
    rf._save_rf_checkpoint_orig = rf._save_rf_checkpoint
    calls = []

    def stop_after_three(path, checkpoint, log=None):
        rf._save_rf_checkpoint_orig(path, checkpoint, log)
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt

    rf._save_rf_checkpoint = stop_after_three
    with pytest.raises(KeyboardInterrupt):
        run(rf, budget=budget, run_path=str(tmp_path / "part"))

    resumed_phi, resumed_score, _, _ = run(make_rfdropo(), budget=budget, run_path=str(tmp_path / "part"),
                                           resume=True, resume_path=str(tmp_path / "part"))
    np.testing.assert_allclose(resumed_phi, full_phi)
    assert resumed_score == pytest.approx(full_score)


def test_input_validation():
    rf = make_rfdropo()
    with pytest.raises(ValueError, match="multiple of now"):
        run(rf, sample_size=10, now=4)
    with pytest.raises(ValueError, match="now"):
        run(rf, now=2)
    with pytest.raises(ValueError, match="schedule"):
        make_rfdropo(schedule="linear")
    with pytest.raises(ValueError, match="alpha"):
        make_rfdropo(alpha=0)
    with pytest.raises(ValueError, match="rf_initial_obs_noise_var"):
        run(make_rfdropo(), rf_initial_obs_noise_var=[1e-6])


def test_initial_observation_noise_is_reproducible():
    results = []
    for _ in range(2):
        np.random.seed(0)
        results.append(run(make_rfdropo(), budget=16, rf_initial_obs_noise_var=[1e-6, 1e-6]))
    np.testing.assert_allclose(results[0][0], results[1][0])


def test_reset_based_dropo_requires_t_length():
    rf = make_rfdropo()
    with pytest.raises(ValueError, match="t_length"):
        rf.optimize_dynamics_distribution(budget=8)
