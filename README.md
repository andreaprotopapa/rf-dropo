# RF-DROPO

**Reset-Free Domain Randomization Off-Policy Optimization**: infer a Domain Randomization distribution over a simulator's dynamics parameters from as little as a single real-world trajectory, without ever resetting the simulator to intermediate real states.

This package contains the algorithm of the paper:

> **RF-DROPO: Data-Efficient Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies**
> Andrea Protopapa, Gabriele Tiboni, Julien Vandaele, Tatiana Tommasi, Raffaello Camoriano, Christian Duriez, Giuseppe Averta
> *The International Journal of Robotics Research (IJRR)*, 2026
> [Project page](https://andreaprotopapa.github.io/rfdropo/) · [arXiv](https://arxiv.org/abs/2612.34831)

The simulators, benchmark tasks and experiments of the paper live in separate repositories that depend on this package:

- [sofa-dr-rl](https://github.com/andreaprotopapa/sofa-dr-rl): SOFA soft-robot tasks (TrunkReach, TrunkPush, TrunkPushObstacle), RL training, real-robot deployment and figure scripts.
- [genesis-dr-rl](https://github.com/andreaprotopapa/genesis-dr-rl): Worm locomotion task in Genesis (MPM).

## Installation

```bash
pip install git+https://github.com/andreaprotopapa/rf-dropo.git
# or, from a local clone
pip install -e .
```

Requires Python ≥ 3.8, `numpy`, `scipy` and `nevergrad`. The paper's experiments used `nevergrad==0.11.0`; newer versions give the same results (tested with 1.0.12).

## Quick start

```bash
python examples/toy_example.py
```

```python
from rfdropo import RFDROPO

rfdropo = RFDROPO(sim_env, seed=0)                      # sim_env: vectorized env, num_envs == now
rfdropo.set_offline_dataset(dataset, n=1)               # a single real trajectory
best_phi, score, mse, elapsed_min = rfdropo.optimize_dynamics_distribution_resetfree(
    budget=1000, sample_size=100, now=10,
    run_path="runs/my_run",                              # optional: results and checkpoints
)
# best_phi = [mean_0, std_0, mean_1, std_1, ...]: use it as the Domain Randomization distribution
```

`dataset` is a dict of numpy arrays: `observations` (T, n), `next_observations` (T, n), `actions` (T, a) and `terminals` (T,), with only the last transition terminal.

### Simulator interface

`sim_env` must be a vectorized gym environment (e.g. a Stable-Baselines3 `VecEnv`, old gym API: `step` returns `obs, reward, done, info`) with `num_envs` equal to `now`, plus:

| Method | Purpose |
|---|---|
| `get_task()` | current dynamics parameters, shape `(num_envs, n_params)` |
| `set_task(tasks)` | set dynamics parameters, shape `(num_envs, n_params)` |
| `get_task_search_bounds()` | `(min_task, max_task)`: search interval of each parameter |
| `get_task_lower_bound(i)`, `get_task_upper_bound(i)` | *optional*: hard bounds when sampling |
| `set_sim_state`, `get_initial_mjstate`, `get_sim_state` | *optional*: reset the simulator to the recorded initial observation |
| `dyn_ind_to_name` | *optional*: parameter names, for printing and logging |

[`rfdropo/toy.py`](rfdropo/toy.py) is a complete, minimal example.

### Main options

The defaults are the settings used in the paper.

| Option | Paper | Description |
|---|---|---|
| `schedule="horizon"`, `alpha=1` | Sec. 4.3, Eq. 4 | Horizon scheduling: the objective covers the first τ transitions, and τ grows from 1 to T over the M CMA-ES iterations at rate α. `schedule="none"` uses the whole trajectory from the start ("No scheduling", Sec. 5.3.4). Constructor arguments. |
| `sample_size` | K | Monte Carlo samples per likelihood estimate (multiple of `now`). |
| `epsilon=1e-4`, `additive_variance=True` | ϵ, Eq. 3 | Additive homoscedastic variance of the next-state distribution. |
| `normalize=True`, `logstdevs=True` | | Normalized search space and log-space standard deviations for CMA-ES. |
| `rf_initial_obs_noise_var` | Sec. 5.4 | Gaussian noise added to the recorded initial observation. |
| `initial_state_perturbation` | Sec. 5.3.6 | Perturb the simulator initialization (requires env support). |
| `resume`, `resume_path` | | Resume an interrupted run from its checkpoint. |
| `wandb` | | Pass the `wandb` module to log the optimization. Optional. |

`schedule="discount"` and `"horizon_discount"` are experimental discount-factor schedules; they are not used for the paper's results.

`rfdropo.denormalize_phi(phi, min_task, max_task)` and `normalize_phi` convert a phi between the normalized search space and parameter units (`best_phi` is already returned in parameter units).

The original, reset-based DROPO (used as a reference on rigid robots, Appendix D) is available as `optimize_dynamics_distribution`, with `RFDROPO(sim_env, t_length=1)`.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

```bibtex
@article{protopapa2026rfdropo,
  title         = {RF-DROPO: Data-Efficient Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies},
  author        = {Protopapa, Andrea and Tiboni, Gabriele and Vandaele, Julien and Tommasi, Tatiana and Camoriano, Raffaello and Duriez, Christian and Averta, Giuseppe},
  journal       = {The International Journal of Robotics Research},
  year          = {2026},
  note          = {To appear},
  eprint        = {2612.34831},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.34831}
}
```

RF-DROPO builds on DROPO:

```bibtex
@article{tiboni2023dropo,
  title   = {DROPO: Sim-to-Real Transfer with Offline Domain Randomization},
  author  = {Tiboni, Gabriele and Arndt, Karol and Kyrki, Ville},
  journal = {Robotics and Autonomous Systems},
  year    = {2023}
}
```

## License

MIT, see [LICENSE](LICENSE). RF-DROPO builds on [DROPO](https://github.com/gabrieletiboni/dropo) (MIT, © 2022 Gabriele Tiboni).
