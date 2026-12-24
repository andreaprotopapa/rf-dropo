"""Infer the mass and damping of a toy system from a single trajectory.

    python examples/toy_example.py

A "real" trajectory is generated with mass=1.2 and damping=0.4, then RF-DROPO
estimates a distribution over both parameters by replaying its actions in 4
parallel simulated systems, without resetting them to intermediate states.
"""
import numpy as np

from rfdropo import RFDROPO
from rfdropo.toy import ToyMassSpringDamperVecEnv, collect_trajectory

TRUE_TASK = (1.2, 0.4)
NOW = 4  # parallel simulated environments

np.random.seed(42)
dataset = collect_trajectory(task=TRUE_TASK, n_steps=50)
sim_env = ToyMassSpringDamperVecEnv(num_envs=NOW)

rfdropo = RFDROPO(sim_env, seed=42)  # horizon scheduling with alpha = 1 by default
rfdropo.set_offline_dataset(dataset, n=1)

best_phi, score, mse, elapsed_min = rfdropo.optimize_dynamics_distribution_resetfree(
    budget=500,
    epsilon=1e-5,  # the paper uses 1e-4 (default); smaller here, as the toy system is noise-free
    sample_size=20,  # K Monte Carlo samples per likelihood estimate
    now=NOW,
    run_path=None,  # set a directory to save results and checkpoints
)

print("\nTrue parameters:", dict(zip(["mass", "damping"], TRUE_TASK)))
print("Inferred distribution (mean, std):")
print(rfdropo.pretty_print_bounds(best_phi))
print(f"MSE: {mse:.2e}  -  elapsed: {elapsed_min:.2f} min")
