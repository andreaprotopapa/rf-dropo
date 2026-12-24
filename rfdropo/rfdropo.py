"""RF-DROPO: Reset-Free Domain Randomization Off-Policy Optimization.

Given a single trajectory collected on the real system, RF-DROPO estimates a
posterior distribution over the simulator's dynamics parameters, to be used as
the Domain Randomization distribution for training RL policies in simulation.

The class also exposes the original reset-based DROPO
(``optimize_dynamics_distribution``), which requires the simulator state to be
set to every intermediate real state; it is used in the paper as a reference
on rigid-body benchmarks (Appendix D).

References:
    A. Protopapa, G. Tiboni, J. Vandaele, T. Tommasi, R. Camoriano, C. Duriez,
    G. Averta. "RF-DROPO: Data-Efficient Adaptive Domain Randomization for
    Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies". IJRR, 2026.

    G. Tiboni, K. Arndt, V. Kyrki. "DROPO: Sim-to-Real Transfer with Offline
    Domain Randomization". Robotics and Autonomous Systems, 2023.
"""
import json
import math
import os
import pickle
import random
import time
from copy import deepcopy
from multiprocessing import Pool

import nevergrad as ng
import numpy as np
from scipy.stats import multivariate_normal, truncnorm

from ._logging import WandbLogger
from .schedules import VALID_SCHEDULES, discount_schedule, discount_weights, horizon_schedule

# Environments that expose ``set_sim_state`` but must NOT be reset to the
# recorded initial state (their initial state is fixed by the scene itself).
NO_STATE_RESET_ENV_IDS = ("trunk-v0", "trunkcube-v0")

# Number of reference markers along the Trunk robot, used by ``clip_state``.
TRUNK_N_MARKERS = 21

CHECKPOINT_REQUIRED_KEYS = (
    "optim", "i_next", "start", "time_per_iter", "horizon",
    "samples", "fits", "losses", "distances", "mses",
    "gamma_history", "horizon_history", "last_state_weight_history",
    "np_random_state", "python_random_state",
)


class RFDROPO:
    """Reset-Free Domain Randomization Off-Policy Optimization (RF-DROPO).

    Official implementation of RF-DROPO, from the paper "RF-DROPO: Data-Efficient
    Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot
    Control Policies" (IJRR, 2026). Project page: https://andreaprotopapa.github.io/rfdropo/

    RF-DROPO models the randomization distribution p_phi(xi) over the d simulator
    parameters xi as d independent Gaussians, phi = [mean_1, std_1, ..., mean_d, std_d],
    and finds the phi that maximizes the likelihood of a real trajectory of T
    transitions (Eq. 2):

        phi* = argmax_phi  sum_{t=0}^{tau-1}  log P_phi(s_{t+1} | s_0, a_{0:t})

    The simulator is reset only to the known initial state s_0, and the recorded
    actions a_{0:t} are replayed open-loop. Each P_phi(s_{t+1} | s_0, a_{0:t}) is a
    Gaussian whose mean and covariance are estimated from K Monte Carlo rollouts with
    xi ~ p_phi(xi), plus a diagonal regularization epsilon*I (Eq. 3). CMA-ES optimizes
    phi, and horizon scheduling grows the horizon tau from 1 to T over the M
    optimization iterations (Sec. 4.3, Eq. 4).

    Main methods
    ------------
    set_offline_dataset(...)
        Sets the real-world trajectory used by RF-DROPO.
    optimize_dynamics_distribution_resetfree(...)
        Runs RF-DROPO and returns the inferred distribution phi.
    optimize_dynamics_distribution(...)
        Runs the original, reset-based DROPO (reference method, Appendix D).

    Simulator interface
    -------------------
    The simulated environment must be a vectorized gym environment (e.g. a
    Stable-Baselines3 ``VecEnv``) whose ``num_envs`` equals the number of
    parallel workers ``now``, and must implement:

    - ``get_task()``: current dynamics parameters, one row per sub-env;
    - ``set_task(tasks)``: set dynamics parameters, shape ``(num_envs, dim)``;
    - ``get_task_search_bounds()``: ``(min_task, max_task)`` search space.

    Optional methods: ``get_task_lower_bound(i)`` / ``get_task_upper_bound(i)``
    (hard bounds for sampling), ``set_sim_state`` / ``get_sim_state`` /
    ``get_initial_mjstate`` (reset the simulator to the recorded initial
    state), ``dyn_ind_to_name`` (parameter names, for printing and logging),
    and ``set_physical_initial_state_mismatch`` /
    ``clear_physical_initial_state_mismatch`` (initial-state sensitivity study,
    Section 5.3.6).
    """

    def __init__(self,
                 sim_env,
                 t_length=None,
                 seed=0,
                 scaling=False,
                 sync_parall=True,
                 clip_state=None,
                 schedule="horizon",
                 alpha=1.0,
                 gamma_min=0.98,
                 gamma_alpha=1.0,
                 normalize_discount_weights=False,
                 reset_to_initial_state=None):
        """
        Args:
            sim_env: simulated environment (vectorized for RF-DROPO).
            t_length: ``None`` for RF-DROPO. For reset-based DROPO, the lambda
                hyperparameter: number of consecutive actions executed for each
                likelihood evaluation.
            seed: random seed.
            scaling: if True, rescale each state dimension (reset-based DROPO only).
            sync_parall: reset-based DROPO only. If True, match the number of
                evaluations to CMA's population size w.r.t. the parallel workers.
            clip_state: Trunk/TrunkCube environments only. Number of the 21
                Trunk markers used in the likelihood (randomly subsampled once).
                With reset-based DROPO, number of leading state dimensions kept.
            schedule: ``"horizon"`` (default, used for all the paper's results):
                horizon scheduling, Sec. 4.3. ``"none"``: the whole trajectory
                from the first iteration ("No scheduling", Sec. 5.3.4).
                ``"discount"`` and ``"horizon_discount"``: experimental
                discount-factor ablations, not used in the paper.
            alpha: horizon-growth rate alpha of Eq. 4 (default 1, as in the paper).
            gamma_min, gamma_alpha: discount-factor schedule (ablation only).
            normalize_discount_weights: rescale discount weights to mean 1.
            reset_to_initial_state: force (True) or disable (False) resetting
                the simulator to the recorded initial observation through
                ``set_sim_state``. ``None`` decides automatically.
        """
        if not (t_length is None or t_length > 0):
            raise ValueError("t_length must be None or a positive integer.")
        if schedule not in VALID_SCHEDULES:
            raise ValueError(f"schedule must be one of {VALID_SCHEDULES}, got {schedule!r}.")
        if alpha <= 0.0:
            raise ValueError("alpha must be positive.")
        if not (0.0 < gamma_min <= 1.0):
            raise ValueError("gamma_min must satisfy 0 < gamma_min <= 1.")
        if gamma_alpha <= 0.0:
            raise ValueError("gamma_alpha must be positive.")

        self.sim_env = sim_env
        self._vectorized = np.asarray(self.sim_env.reset()).ndim == 2

        self.t_length = t_length
        self.scaling = scaling
        if self.scaling:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler(copy=True)
        else:
            self.scaler = None

        self.T = None
        self.seed = seed
        random.seed(seed)
        self.sync_parall = sync_parall

        self.clip_state = clip_state
        self.schedule = schedule
        self.alpha = alpha
        self.gamma_min = float(gamma_min)
        self.gamma_alpha = float(gamma_alpha)
        self.normalize_discount_weights = bool(normalize_discount_weights)

        self._raw_mjstate = None
        if hasattr(self.sim_env, "get_sim_state"):
            if self._vectorized:
                if self._env_id() not in NO_STATE_RESET_ENV_IDS:
                    # Fresh full simulator state, used to reset the env at each target state visited
                    self._raw_mjstate = deepcopy(self.sim_env.get_sim_state())[0]
            elif not hasattr(self.sim_env, "config"):
                self._raw_mjstate = deepcopy(self.sim_env.get_sim_state())

        if reset_to_initial_state is None:
            reset_to_initial_state = (hasattr(self.sim_env, "set_sim_state")
                                      and self._env_id() not in NO_STATE_RESET_ENV_IDS)
        self.reset_to_initial_state = bool(reset_to_initial_state)

        self.random_tuple_id = None
        if self.clip_state is not None and self._scene() in ("Trunk", "TrunkCube"):
            self.random_tuple_id = random.sample(range(TRUNK_N_MARKERS), clip_state)

        self._normalize = False
        self._last_phase_seconds = None

    # ------------------------------------------------------------------ #
    # Environment helpers
    # ------------------------------------------------------------------ #

    def is_vectorized(self, env=None):
        if env is None or env is self.sim_env:
            return self._vectorized
        return np.asarray(env.reset()).ndim == 2

    def _env_id(self):
        try:
            if self._vectorized:
                return self.sim_env.get_attr("spec")[0].id
            return self.sim_env.spec.id
        except Exception:
            return None

    def _scene(self):
        try:
            if self._vectorized:
                return self.sim_env.get_attr("config")[0]["scene"]
            return self.sim_env.config["scene"]
        except Exception:
            return None

    def _parameter_names(self):
        try:
            if self._vectorized:
                return self.sim_env.get_attr("dyn_ind_to_name")[0]
            return self.sim_env.dyn_ind_to_name
        except Exception:
            return None

    def _task_dim(self):
        task = self.sim_env.get_task()
        return len(task[0]) if self._vectorized else len(task)

    # ------------------------------------------------------------------ #
    # Dataset
    # ------------------------------------------------------------------ #

    def set_offline_dataset(self, T, indexes=None, n=None, sparse_mode=False):
        """Set the offline dataset of real-world transitions.

        Args:
            T: dict with keys ``observations`` (t, n), ``next_observations``
                (t, n), ``actions`` (t, a) and ``terminals`` (t,) booleans.
            indexes: explicit list of transition indexes to use.
            n: number of trajectories to use (number of single transitions
                with ``sparse_mode``). RF-DROPO uses a single trajectory.
            sparse_mode: reset-based DROPO only. Use random sparse
                transitions rather than full episodes.
        """
        for key in ("observations", "next_observations", "actions", "terminals"):
            if key not in T:
                raise ValueError(f"The offline dataset is missing the '{key}' key.")

        self.T = T
        self.sparse_mode = sparse_mode

        if indexes is None:
            if self.sparse_mode:
                if n is None:  # Use all transitions in `T`
                    self.transitions = list(range(len(self.T["observations"]) - self.t_length))
                else:  # Random subset of `n` sparse transitions
                    self.transitions = self._get_subset_sparse_transitions(n)
            else:  # First `n` trajectories of `T`
                self.transitions = self._get_ordered_n_trajectories(n)
        else:
            self.transitions = indexes

        if self.scaling:
            self.scaler.fit(self.T["next_observations"])

    # ------------------------------------------------------------------ #
    # Distribution parameters phi = [mean_0, std_0, mean_1, std_1, ...]
    # ------------------------------------------------------------------ #

    def get_means(self, phi):
        return np.array(phi)[::2]

    def get_stdevs(self, phi):
        return np.array(phi)[1::2]

    def pretty_print_bounds(self, phi):
        names = self._parameter_names()
        return "\n".join(
            (str(names[i]) if names is not None else f"param_{i}")
            + ":\t" + str(round(phi[i * 2], 5)) + ", " + str(round(phi[i * 2 + 1], 5))
            for i in range(len(phi) // 2)
        )

    def _build_search_space(self, normalize, logstdevs):
        """Initialize the CMA-ES search space and the parameter bounds.

        Means are searched in [min_task, max_task]; standard deviations in
        [~1e-5, width/4]. With ``normalize`` both are mapped to [0, 4].
        """
        dim_task = self._task_dim()
        self.parameter_bounds = np.empty((dim_task, 2, 2), float)
        self.normalized_width = 4
        self.logstdevs = logstdevs
        self._normalize = normalize

        min_task, max_task = self.sim_env.get_task_search_bounds()
        search_space = []
        initial_phi = []

        for i in range(dim_task):
            width = max_task[i] - min_task[i]

            # Mean: initialized somewhat around the center of the search interval
            initial_mean = (min_task[i] + width / 4) + np.random.rand() * ((max_task[i] - width / 4) - (min_task[i] + width / 4))
            if normalize:
                search_space.append(ng.p.Scalar(init=self.normalized_width * 0.5).set_bounds(lower=0, upper=self.normalized_width))
            else:
                search_space.append(ng.p.Scalar(init=initial_mean).set_bounds(lower=min_task[i], upper=max_task[i]))
            self.parameter_bounds[i, 0, 0] = min_task[i]
            self.parameter_bounds[i, 0, 1] = max_task[i]
            initial_phi.append(initial_mean)

            # Standard deviation
            initial_std = width / 8
            stdev_lower_bound = np.min([0.00001, initial_std - 1e-5])
            stdev_upper_bound = width / 4
            if normalize:
                if logstdevs:  # Recommended: optimize stdevs in log-space
                    search_space.append(ng.p.Scalar(init=self.normalized_width / 2).set_bounds(lower=0, upper=self.normalized_width))
                else:
                    search_space.append(ng.p.Scalar(init=self.normalized_width * (initial_std - stdev_lower_bound) / (stdev_upper_bound - stdev_lower_bound)).set_bounds(lower=0, upper=self.normalized_width))
            else:  # Not recommended with CMA-ES (identity matrix as starting cov_matrix)
                search_space.append(ng.p.Scalar(init=initial_std).set_bounds(lower=stdev_lower_bound, upper=stdev_upper_bound))
            self.parameter_bounds[i, 1, 0] = stdev_lower_bound
            self.parameter_bounds[i, 1, 1] = stdev_upper_bound

            initial_phi.append(initial_std)

        return search_space, initial_phi, (min_task, max_task)

    def _denormalize_bounds(self, phi):
        """Map normalized means and stdevs in ``phi`` back to their original space."""
        new_phi = []
        for i in range(len(phi) // 2):
            norm_mean = phi[i * 2]
            norm_std = phi[i * 2 + 1]
            mean = (norm_mean * (self.parameter_bounds[i, 0, 1] - self.parameter_bounds[i, 0, 0])) / self.normalized_width + self.parameter_bounds[i, 0, 0]
            if not self.logstdevs:
                std = (norm_std * (self.parameter_bounds[i, 1, 1] - self.parameter_bounds[i, 1, 0])) / self.normalized_width + self.parameter_bounds[i, 1, 0]
            else:
                std = self.parameter_bounds[i, 1, 0] * ((self.parameter_bounds[i, 1, 1] / self.parameter_bounds[i, 1, 0]) ** (norm_std / self.normalized_width))
            new_phi.append(mean)
            new_phi.append(std)
        return new_phi

    def _to_original_space(self, phi):
        return self._denormalize_bounds(phi) if self._normalize else list(phi)

    def sample_truncnormal(self, phi, size=1):
        """Sample ``size`` dynamics parameters from the distribution ``phi``.

        Each parameter follows a normal distribution truncated at 2 standard
        deviations, and is further clipped to the env's hard bounds if any.
        """
        a, b = -2, 2
        sample = []
        for i in range(len(phi) // 2):
            mean = phi[i * 2]
            std = phi[i * 2 + 1]
            lower_bound = self.sim_env.get_task_lower_bound(i) if hasattr(self.sim_env, "get_task_lower_bound") else 0.0001
            upper_bound = self.sim_env.get_task_upper_bound(i) if hasattr(self.sim_env, "get_task_upper_bound") else 1000000000

            attempts = 0
            obs = truncnorm.rvs(a, b, loc=mean, scale=std, size=size)
            while np.any((obs < lower_bound) | (obs > upper_bound)):
                out = (obs < lower_bound) | (obs > upper_bound)
                obs[out] = truncnorm.rvs(a, b, loc=mean, scale=std, size=len(obs[out]))
                attempts += 1
                if attempts > 20:
                    obs[obs < lower_bound] = lower_bound
                    obs[obs > upper_bound] = upper_bound
                    print(f"Warning - Not all samples were >= {lower_bound} or <= {upper_bound} after 20 attempts. "
                          "Setting them to their min/max bound values, respectively.")
            sample.append(obs)
        return np.array(sample).T

    # ------------------------------------------------------------------ #
    # RF-DROPO
    # ------------------------------------------------------------------ #

    def optimize_dynamics_distribution_resetfree(self,
                                                 opt="cma",
                                                 budget=1000,
                                                 additive_variance=True,
                                                 epsilon=1e-4,
                                                 rf_initial_obs_noise_var=None,
                                                 initial_state_perturbation=None,
                                                 sample_size=100,
                                                 now=1,
                                                 normalize=True,
                                                 logstdevs=True,
                                                 clip_episode_length=None,
                                                 wandb=None,
                                                 run_path=None,
                                                 output_prefix="",
                                                 resume=False,
                                                 resume_path=None,
                                                 debug_initial_state_mismatch=False):
        """Run RF-DROPO (Algorithm 1 of the paper).

        At each of the M = ceil(budget / popsize) CMA-ES iterations, every
        candidate phi is scored with the log-likelihood of the first tau real
        transitions (Eq. 2-3), where tau follows the horizon schedule (Eq. 4).
        Each estimate uses K = ``sample_size`` rollouts, reset only to the
        initial state and replaying the real actions open-loop.

        The defaults are the settings used in the paper.

        Args:
            opt: nevergrad optimizer name (``"cma"``: CMA-ES, as in the paper).
            budget: number of objective-function evaluations.
            additive_variance: add ``epsilon * I`` to the covariance of the
                next-state distribution (Eq. 3).
            epsilon: additive homoscedastic variance epsilon (1e-4 in the paper).
            rf_initial_obs_noise_var: per-dimension variance of a Gaussian
                noise added once to the recorded initial observation.
            initial_state_perturbation: dict (or object) with ``cable_offsets``
                and ``settle_steps``: perturbs the simulator initialization
                (Section 5.3.6). Requires env support.
            sample_size: number K of Monte Carlo samples per likelihood
                estimate; must be a multiple of ``now``.
            now: number of parallel environments (``sim_env.num_envs``).
            normalize: normalize the search space to [0, 4] (recommended).
            logstdevs: optimize stdevs in log space (recommended).
            clip_episode_length: if set, only use the first transitions.
            wandb: the ``wandb`` module with an active run, or ``None``.
            run_path: output directory for results and checkpoints, or ``None``.
            output_prefix: prefix added to the output file names.
            resume: resume an interrupted run from ``resume_path``.
            resume_path: directory of the run to resume.
            debug_initial_state_mismatch: sanity check that
                ``initial_state_perturbation`` changes the objective.

        Returns:
            ``(best_phi, score, mse, elapsed_minutes)``, where ``best_phi`` is
            ``[mean_0, std_0, mean_1, std_1, ...]`` in the original space,
            ``score`` the negative log-likelihood on the full trajectory, and
            ``mse`` the mean squared state distance of the mean rollout.
        """
        log = WandbLogger(wandb)
        output_prefix = output_prefix or ""

        if not self._vectorized:
            raise ValueError("RF-DROPO expects a vectorized gym environment as sim_env (e.g. a SB3 VecEnv).")
        if sample_size % now != 0:
            raise ValueError(f"sample_size ({sample_size}) must be a multiple of now ({now}) for RF-DROPO.")
        if self.sim_env.num_envs != now:
            raise ValueError(f"The number of parallel environments ({self.sim_env.num_envs}) must be equal to now ({now}).")
        if not hasattr(self.sim_env, "get_task_search_bounds"):
            raise ValueError("The environment needs a get_task_search_bounds() method returning the search space of each dynamics parameter.")
        if np.where(self.T["terminals"][self.transitions] == True)[0].shape[0] != 1:  # noqa: E712
            raise ValueError("RF-DROPO uses a single target trajectory: call set_offline_dataset(..., n=1).")

        rf_initial_obs_noise_var = self._check_obs_noise_var(rf_initial_obs_noise_var)
        if initial_state_perturbation is not None:
            self._set_physical_initial_state_mismatch(initial_state_perturbation)

        if clip_episode_length is not None:
            self.transitions = self.transitions[:clip_episode_length]
            self.T["terminals"][self.transitions[-1]] = True
            print(f"WARNING! clip_episode_length is being used. Actual episode length is {len(self.transitions)}")

        episode_length = len(self.transitions)

        search_space, initial_phi, (min_task, max_task) = self._build_search_space(normalize, logstdevs)
        log.record("initial_phi", initial_phi)
        print("Initial means and st.devs:\n---------------")
        print(self.pretty_print_bounds(initial_phi))

        # Resuming: prefer the full checkpoint (optimizer state, histories, RNG states).
        # Without one, rebuild the search space around the saved best_phi.npy; this
        # fallback needs the wandb config of the interrupted run.
        checkpoint_state = None
        if resume:
            if resume_path is None:
                raise ValueError("resume=True requires resume_path.")
            checkpoint_load_path = self._rf_checkpoint_path(resume_path, output_prefix)
            if os.path.isfile(checkpoint_load_path):
                checkpoint_state = self._load_rf_checkpoint(checkpoint_load_path)
            else:
                print(f"WARNING: resume was requested but the RF-DROPO checkpoint was not found: "
                      f"{checkpoint_load_path}. Falling back to best_phi-based resume.")
        resume_from_best_phi = resume and checkpoint_state is None

        if not resume_from_best_phi:
            params = ng.p.Tuple(*search_space)
            debug_phi = [x.value for x in search_space]
        else:
            params, debug_phi = self._search_space_from_best_phi(resume_path, output_prefix, normalize, min_task, max_task)
            print(f"Resume inference from iteration n. {log.config_value('opt_iteration_i')} "
                  f"- horizon {log.config_value('horizon')}.")
            print("Actual best means and st.devs:\n---------------")
            print(self.pretty_print_bounds(self._to_original_space(debug_phi)))

        instru = ng.p.Instrumentation(phi=params,
                                      sample_size=sample_size,
                                      epsilon=epsilon,
                                      rf_initial_obs_noise=None,
                                      additive_variance=additive_variance,
                                      normalize=normalize)
        optim = self._get_ng_optimizer(opt)(parametrization=instru, budget=budget, num_workers=now)

        if resume_from_best_phi:
            start = log.config_value("start_time")
            time_per_iter = log.config_value("time_per_iter")
        else:
            start = time.time()
            time_per_iter = 0
            if not resume:
                log.config({"start_time": start})

        print("CMA population size:", optim.es.popsize)
        log.summary("CMA_pop_size", optim.es.popsize)
        tot_opt_iterations = math.ceil(budget / optim.es.popsize)
        i_start = log.config_value("opt_iteration_i") - 1 if resume_from_best_phi else 0
        horizon = log.config_value("horizon") if resume_from_best_phi else episode_length

        schedule = self.schedule
        log.config({"schedule": schedule, "alpha": self.alpha})
        if schedule in ("discount", "horizon_discount"):
            log.config({"gamma_min": self.gamma_min, "gamma_alpha": self.gamma_alpha,
                        "normalize_discount_weights": self.normalize_discount_weights})
        print(f"Schedule: {schedule} (alpha={self.alpha})")

        rf_initial_obs_noise = None
        if rf_initial_obs_noise_var is not None:
            rf_initial_obs_noise = np.random.normal(loc=0.0, scale=np.sqrt(rf_initial_obs_noise_var),
                                                    size=rf_initial_obs_noise_var.shape[0])
            log.summary("rf_initial_obs_noise", rf_initial_obs_noise.tolist())
            log.config({"rf_initial_obs_noise_var": rf_initial_obs_noise_var.tolist()})

        if checkpoint_state is not None:
            optim = checkpoint_state["optim"]
            i_start = int(checkpoint_state["i_next"])
            start = checkpoint_state["start"]
            time_per_iter = checkpoint_state["time_per_iter"]
            horizon = checkpoint_state["horizon"]
            rf_initial_obs_noise = checkpoint_state.get("rf_initial_obs_noise", rf_initial_obs_noise)
            np.random.set_state(checkpoint_state["np_random_state"])
            random.setstate(checkpoint_state["python_random_state"])
            print(f"RF-DROPO checkpoint loaded: {checkpoint_load_path}")
            print(f"Resume from completed iteration {i_start}/{tot_opt_iterations}.")
            log.summary("rf_dropo_checkpoint_loaded", checkpoint_load_path)

        if debug_initial_state_mismatch:
            self._debug_initial_state_mismatch(initial_state_perturbation, debug_phi, sample_size, epsilon,
                                               rf_initial_obs_noise, additive_variance, normalize, episode_length, log)

        if checkpoint_state is not None:
            history = {key: checkpoint_state[key] for key in (
                "losses", "distances", "mses", "samples", "fits",
                "gamma_history", "horizon_history", "last_state_weight_history")}
        else:
            history = {key: [] for key in (
                "losses", "distances", "mses", "samples", "fits",
                "gamma_history", "horizon_history", "last_state_weight_history")}

        for i in range(i_start, tot_opt_iterations):
            est_time_left = self._seconds_to_human_time(time_per_iter * (tot_opt_iterations - i)) if time_per_iter != 0 else "-"
            print(f"Opt. iteration {i + 1}/{tot_opt_iterations}. Est. time left: {est_time_left}")
            log.record("opt_iteration_tot", tot_opt_iterations)
            log.config({"tot_opt_iterations": tot_opt_iterations})
            log.record("opt_iteration_i", i + 1)
            log.record("est_time_left", est_time_left)

            horizon, gamma = self._schedule_step(schedule, i, tot_opt_iterations, episode_length)

            n_included = int(horizon)
            raw_weights = gamma ** np.arange(n_included, dtype=float)
            weight_sum = float(np.sum(raw_weights)) if n_included > 0 else 0.0
            if self.normalize_discount_weights and n_included > 0:
                weights_for_log = n_included * raw_weights / weight_sum
            else:
                weights_for_log = raw_weights
            first_weight = float(weights_for_log[0]) if n_included > 0 else float("nan")
            last_weight = float(weights_for_log[-1]) if n_included > 0 else float("nan")
            effective_horizon = float(np.sum(weights_for_log)) if n_included > 0 else 0.0
            print(f"\tschedule={schedule} gamma={gamma:.6f} horizon={horizon} "
                  f"first_state_weight={first_weight:.6f} last_included_state_weight={last_weight:.6f} "
                  f"sum_discount_weights={weight_sum:.6f} effective_horizon={effective_horizon:.6f}")

            history["gamma_history"].append(gamma)
            history["horizon_history"].append(horizon)
            history["last_state_weight_history"].append(last_weight)

            # One objective evaluation at a time: parallelization happens inside it, over the sub-envs.
            fit, X = [], []
            while len(X) < optim.es.popsize:
                x = optim.ask()
                fit_next, _ = self._L_target_given_phi_resetfree(**{
                    **x.kwargs, "horizon": horizon, "gamma": gamma, "it": len(X),
                    "rf_initial_obs_noise": rf_initial_obs_noise,
                    "initial_state_perturbation": initial_state_perturbation})
                X.append(x)
                fit.append(fit_next)
            for x, r in zip(X, fit):
                optim.tell(x, r)

            history["samples"].append(X)
            history["fits"].append(fit)
            if run_path is not None:
                with open(self._out(run_path, output_prefix, "optim_samples.pkl"), "wb") as f:
                    pickle.dump(history["samples"], f)
                with open(self._out(run_path, output_prefix, "optim_fits.pkl"), "wb") as f:
                    pickle.dump(history["fits"], f)

            time_per_iter = (time.time() - start) / (i + 1)
            log.record("time_per_iter", time_per_iter)

            recommendation = optim.recommend()
            elapsed = time.time() - start

            phi = recommendation.value[1]["phi"]
            score, distances_i = self._L_target_given_phi_resetfree(**{
                **recommendation.kwargs, "horizon": horizon, "gamma": gamma,
                "rf_initial_obs_noise": rf_initial_obs_noise,
                "initial_state_perturbation": initial_state_perturbation})
            history["losses"].append(score)
            history["distances"].append(distances_i)
            mse = np.mean(distances_i)
            history["mses"].append(mse)

            log.record("best_phi", np.asarray(self._to_original_space(phi), dtype=float).tolist())
            self._log_phi(log, phi, i + 1)
            log.log({
                "horizon": horizon,
                "gamma": gamma,
                "last_state_weight": last_weight,
                "discount_weight_sum": weight_sum,
                "first_state_weight": first_weight,
                "effective_horizon": effective_horizon,
                "schedule": schedule,
                "opt_iteration_i": i + 1,
            })
            log.config({"horizon": horizon, "gamma": gamma})
            log.log({"loss": score, "opt_iteration_i": i + 1})
            log.config({"loss": score})
            log.log({"mse": mse, "opt_iteration_i": i + 1})
            log.config({"mse": mse})

            if run_path is not None:
                self._save_resetfree_outputs(run_path, output_prefix, initial_phi, phi, score, elapsed, horizon, mse,
                                             distances_i, history, log)
                checkpoint = {
                    "version": 1,
                    "optim": optim,
                    "i_next": i + 1,
                    "tot_opt_iterations": tot_opt_iterations,
                    "start": start,
                    "time_per_iter": time_per_iter,
                    "horizon": horizon,
                    "gamma": gamma,
                    "phi": phi,
                    "best_phi": self._to_original_space(phi),
                    "score": score,
                    "mse": mse,
                    **history,
                    "rf_initial_obs_noise": rf_initial_obs_noise,
                    "np_random_state": np.random.get_state(),
                    "python_random_state": random.getstate(),
                }
                self._save_rf_checkpoint(self._rf_checkpoint_path(run_path, output_prefix), checkpoint, log)

        elapsed = round((time.time() - start) / 60, 4)

        if len(history["gamma_history"]) > 0:
            print(f"Final RF gamma (last opt iteration): {history['gamma_history'][-1]:.6f}.")

        recommendation = optim.recommend()  # Final minimum found
        score, distances = self._L_target_given_phi_resetfree(**{
            **recommendation.kwargs, "rf_initial_obs_noise": rf_initial_obs_noise,
            "initial_state_perturbation": initial_state_perturbation})

        return self._to_original_space(recommendation.value[1]["phi"]), score, np.mean(distances), elapsed

    def _schedule_step(self, schedule, i, M, T):
        """Return ``(horizon tau_i, gamma_i)`` at optimization iteration ``i`` of ``M``,
        for a trajectory of ``T`` transitions."""
        if schedule == "none":
            return T, 1.0
        if schedule == "horizon":
            return horizon_schedule(i, M, T, self.alpha), 1.0
        if schedule == "discount":
            return T, discount_schedule(i, M, self.gamma_min, self.gamma_alpha)
        if schedule == "horizon_discount":
            return (horizon_schedule(i, M, T, self.alpha),
                    discount_schedule(i, M, self.gamma_min, self.gamma_alpha))
        raise ValueError(f"Unknown schedule: {schedule!r}")

    def _L_target_given_phi_resetfree(self,
                                      phi,
                                      sample_size,
                                      epsilon,
                                      rf_initial_obs_noise,
                                      additive_variance,
                                      normalize,
                                      initial_state_perturbation=None,
                                      horizon=None,
                                      gamma=1.0,
                                      it=0,
                                      force_task_before_reset=False):
        """RF-DROPO objective: negative log-likelihood of the real next states.

        Returns ``(-log_likelihood, distances)``, where ``distances`` holds the
        squared distance between the mean simulated state and the real state
        at each considered transition.
        """
        if normalize:
            phi = self._denormalize_bounds(phi)
        if initial_state_perturbation is not None:
            self._set_physical_initial_state_mismatch(initial_state_perturbation)

        n_cycles = sample_size // self.sim_env.num_envs
        transitions = self.transitions[:horizon] if horizon is not None else self.transitions
        weights = discount_weights(len(transitions), gamma, self.normalize_discount_weights)

        obs_space_dim = self.sim_env.reset()[0].shape[0]
        source_s_prime_samples_per_transition = np.zeros((len(transitions), sample_size, obs_space_dim), float)
        real_s_prime_per_transition = np.zeros((len(transitions), obs_space_dim), float)

        # Collect Monte-Carlo samples
        if it == 0:
            print("Collect Monte-Carlo samples")
        start_sampling = time.perf_counter()
        rollout_seconds = 0.0
        task_before_reset = initial_state_perturbation is not None or force_task_before_reset
        for k in range(n_cycles):
            if task_before_reset:
                # Some scenes (e.g. TrunkCube in SOFA) read the dynamics parameters when the scene
                # is built at reset: set them first, so that the rollout uses the sampled candidate.
                sampled_tasks = self.sample_truncnormal(phi, self.sim_env.num_envs)
                self.sim_env.set_task(sampled_tasks)
                if initial_state_perturbation is not None:
                    self._set_physical_initial_state_mismatch(initial_state_perturbation)
            self.sim_env.reset()

            initial_observation = self.T["observations"][0]
            if rf_initial_obs_noise is not None:
                initial_observation = initial_observation + rf_initial_obs_noise
            if self.reset_to_initial_state:
                self.sim_env.set_sim_state(self.sim_env.get_initial_mjstate(initial_observation, self._raw_mjstate))

            if not task_before_reset:
                sampled_tasks = self.sample_truncnormal(phi, self.sim_env.num_envs)
                self.sim_env.set_task(sampled_tasks)

            # Replay the real action sequence open-loop, without intermediate resets
            start_rollout = time.perf_counter()
            for t in transitions:
                action = self.T["actions"][t]
                vec_action = np.repeat(action[np.newaxis, :], self.sim_env.num_envs, axis=-2)
                s_prime, _, _, _ = self.sim_env.step(vec_action)
                if self.scaling:
                    raise NotImplementedError("scaling is not supported by RF-DROPO.")
                source_s_prime_samples_per_transition[t, (k * self.sim_env.num_envs):((k + 1) * self.sim_env.num_envs), :] = s_prime[:, :]
                real_s_prime_per_transition[t, :] = self.T["next_observations"][t]
            rollout_seconds += time.perf_counter() - start_rollout
        end_sampling = time.perf_counter()
        self._last_phase_seconds = {
            "sampling": float(end_sampling - start_sampling),
            "rollout": float(rollout_seconds),
            "likelihood": None,
        }
        if it == 0:
            print(f"\tTime elapsed ({len(transitions)} transitions): ", self._seconds_to_human_time(end_sampling - start_sampling))

        # Estimate the likelihood of the real next states
        if it == 0:
            print("Estimate likelihood of real s_prime")
        start_evaluation = time.perf_counter()
        likelihood = 0
        distances = []
        for local_t, t in enumerate(transitions):
            s_prime_samples = source_s_prime_samples_per_transition[t]
            real_s_prime = real_s_prime_per_transition[t]
            if self.clip_state is not None:
                s_prime_samples, real_s_prime = self._subsample_trunk_markers(s_prime_samples, real_s_prime)

            cov_matrix = np.cov(s_prime_samples, rowvar=0)
            mean = np.mean(s_prime_samples, axis=0)
            distances.append(self._distance(mean, real_s_prime))
            if additive_variance:
                cov_matrix = cov_matrix + np.diag(np.repeat(epsilon, mean.shape[0]))

            multi_normal = multivariate_normal(mean=mean, cov=cov_matrix, allow_singular=True)
            likelihood += weights[local_t] * multi_normal.logpdf(real_s_prime)

        self._last_phase_seconds["likelihood"] = float(time.perf_counter() - start_evaluation)
        if it == 0:
            print(f"\tTime elapsed ({len(transitions)} transitions): ", self._seconds_to_human_time(time.perf_counter() - start_evaluation))

        if np.isinf(likelihood):
            print("WARNING: infinite likelihood encountered.")

        return -1 * likelihood, distances

    def _subsample_trunk_markers(self, s_prime_samples, real_s_prime):
        """Keep only ``clip_state`` of the 21 Trunk markers in the likelihood.

        Trunk observations are the (x, y, z) positions of the markers followed
        by the goal (3 values, Trunk) or the cube and goal (10 values, TrunkCube).
        """
        scene = self._scene()
        if scene == "Trunk":
            n_tail = 3
        elif scene == "TrunkCube":
            n_tail = 10
        else:
            return s_prime_samples, real_s_prime

        samples_trunk, samples_tail = s_prime_samples[:, :-n_tail], s_prime_samples[:, -n_tail:]
        real_trunk, real_tail = real_s_prime[:-n_tail], real_s_prime[-n_tail:]
        assert samples_trunk.shape[1] % 3 == 0

        tupled_samples = np.array([[(row[i], row[i + 1], row[i + 2]) for i in range(0, len(row) - 2, 3)] for row in samples_trunk])
        tupled_real = np.array([(real_trunk[i], real_trunk[i + 1], real_trunk[i + 2]) for i in range(0, len(real_trunk) - 2, 3)])

        sub_samples = np.array([row[self.random_tuple_id] for row in tupled_samples]).reshape(samples_trunk.shape[0], self.clip_state * 3)
        sub_real = tupled_real[self.random_tuple_id].reshape(self.clip_state * 3)

        return np.concatenate((sub_samples, samples_tail), axis=1), np.concatenate((sub_real, real_tail))

    def _check_obs_noise_var(self, var):
        if var is None:
            return None
        var = np.asarray(var, dtype=float)
        expected_obs_dim = self.T["observations"].shape[1]
        if var.ndim != 1:
            raise ValueError(f"rf_initial_obs_noise_var must be a 1D array. Got shape={var.shape}.")
        if var.shape[0] != expected_obs_dim:
            raise ValueError(f"rf_initial_obs_noise_var has length {var.shape[0]}, expected the observation dimension {expected_obs_dim}.")
        if np.any(~np.isfinite(var)):
            raise ValueError("rf_initial_obs_noise_var contains non-finite values.")
        if np.any(var < 0.0):
            raise ValueError("rf_initial_obs_noise_var must contain non-negative values only.")
        return var

    def _search_space_from_best_phi(self, resume_path, output_prefix, normalize, min_task, max_task):
        """Rebuild the search space around the best phi saved by a previous run."""
        phi = np.load(os.path.join(resume_path, output_prefix + "best_phi.npy"))
        search_space = []
        for i, (mean, stdev) in enumerate(zip(self.get_means(phi), self.get_stdevs(phi))):
            width = max_task[i] - min_task[i]
            initial_std = width / 8
            stdev_lower_bound = np.min([0.00001, initial_std - 1e-5])
            stdev_upper_bound = width / 4
            if normalize:
                search_space.append(ng.p.Scalar(init=mean).set_bounds(lower=0, upper=self.normalized_width))
                search_space.append(ng.p.Scalar(init=stdev).set_bounds(lower=0, upper=self.normalized_width))
            else:
                search_space.append(ng.p.Scalar(init=mean).set_bounds(lower=min_task[i], upper=max_task[i]))
                search_space.append(ng.p.Scalar(init=stdev).set_bounds(lower=stdev_lower_bound, upper=stdev_upper_bound))
        return ng.p.Tuple(*search_space), [x.value for x in search_space]

    # Initial-state sensitivity (Section 5.3.6)

    @staticmethod
    def _perturbation_value(initial_state_perturbation, key):
        if initial_state_perturbation is None:
            return None
        if isinstance(initial_state_perturbation, dict):
            return initial_state_perturbation[key]
        return getattr(initial_state_perturbation, key)

    def _set_physical_initial_state_mismatch(self, initial_state_perturbation):
        if initial_state_perturbation is None:
            return
        if not hasattr(self.sim_env, "set_physical_initial_state_mismatch"):
            raise ValueError("initial_state_perturbation requires sim_env.set_physical_initial_state_mismatch().")
        cable_offsets = np.asarray(self._perturbation_value(initial_state_perturbation, "cable_offsets"), dtype=float)
        settle_steps = int(self._perturbation_value(initial_state_perturbation, "settle_steps"))
        self.sim_env.set_physical_initial_state_mismatch(cable_offsets, settle_steps)

    def _clear_physical_initial_state_mismatch(self):
        if not hasattr(self.sim_env, "clear_physical_initial_state_mismatch"):
            raise ValueError("debug_initial_state_mismatch requires sim_env.clear_physical_initial_state_mismatch().")
        self.sim_env.clear_physical_initial_state_mismatch()

    def _debug_initial_state_mismatch(self, initial_state_perturbation, debug_phi, sample_size, epsilon,
                                      rf_initial_obs_noise, additive_variance, normalize, episode_length, log):
        """Check that the initial-state perturbation actually changes the objective."""
        if initial_state_perturbation is None:
            raise ValueError("debug_initial_state_mismatch requires initial_state_perturbation.")
        nominal = {
            "cable_offsets": np.zeros_like(np.asarray(self._perturbation_value(initial_state_perturbation, "cable_offsets"), dtype=float)),
            "settle_steps": int(self._perturbation_value(initial_state_perturbation, "settle_steps")),
        }
        common = dict(phi=debug_phi, sample_size=sample_size, epsilon=epsilon, rf_initial_obs_noise=rf_initial_obs_noise,
                      additive_variance=additive_variance, normalize=normalize, horizon=episode_length, it=0)
        random_state = np.random.get_state()
        loss_nominal, _ = self._L_target_given_phi_resetfree(initial_state_perturbation=nominal, **common)
        np.random.set_state(random_state)
        self._set_physical_initial_state_mismatch(initial_state_perturbation)
        loss_perturbed, _ = self._L_target_given_phi_resetfree(initial_state_perturbation=initial_state_perturbation, **common)
        if not np.isfinite(loss_nominal) or not np.isfinite(loss_perturbed):
            raise ValueError(f"Initial-state mismatch debug check is inconclusive: loss_nominal={loss_nominal}, "
                             f"loss_perturbed={loss_perturbed}. Reduce the cable offsets or disable the check.")
        if np.isclose(loss_nominal, loss_perturbed, rtol=0.0, atol=1e-12):
            raise ValueError(f"Initial-state mismatch did not change the objective: loss_nominal={loss_nominal}, "
                             f"loss_perturbed={loss_perturbed}.")
        print(f"Physical initial-state mismatch debug:\n\tloss_nominal: {loss_nominal}\n\tloss_perturbed: {loss_perturbed}")
        log.summary("loss_nominal_initial_state_debug", float(loss_nominal))
        log.summary("loss_perturbed_initial_state_debug", float(loss_perturbed))
        self._set_physical_initial_state_mismatch(initial_state_perturbation)

    # Outputs and checkpoints

    @staticmethod
    def _out(run_path, prefix, name):
        return os.path.join(run_path, prefix + name)

    def _save_resetfree_outputs(self, run_path, output_prefix, initial_phi, phi, score, elapsed, horizon, mse,
                                distances_i, history, log):
        with open(os.path.join(run_path, "RF-DROPO_output.txt"), "w", encoding="utf-8") as file:
            self.output_results(initial_phi, phi, self.sim_env.get_task(), score, elapsed, horizon, mse, file=file)
        np.save(self._out(run_path, output_prefix, "best_phi.npy"), phi)
        np.save(self._out(run_path, output_prefix, "losses.npy"), history["losses"])
        np.save(self._out(run_path, output_prefix, "distances.npy"), np.asarray(history["distances"], dtype=object))
        np.save(self._out(run_path, output_prefix, "last_distances.npy"), distances_i)
        np.save(self._out(run_path, output_prefix, "MSEs.npy"), history["mses"])
        np.save(self._out(run_path, output_prefix, "gamma_history.npy"), np.asarray(history["gamma_history"], dtype=float))
        np.save(self._out(run_path, output_prefix, "horizon_history.npy"), np.asarray(history["horizon_history"], dtype=float))
        np.save(self._out(run_path, output_prefix, "last_state_weight_history.npy"), np.asarray(history["last_state_weight_history"], dtype=float))
        config = log.config_dict()
        if config is not None:
            with open(os.path.join(run_path, "wandb_config.json"), "w") as file:
                json.dump(config, file)

    def _rf_checkpoint_path(self, base_path, output_prefix):
        return os.path.join(base_path, f"{output_prefix or ''}rf_dropo_checkpoint.pkl")

    def _save_rf_checkpoint(self, checkpoint_path, checkpoint, log=None):
        tmp_path = checkpoint_path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(checkpoint, f)
        os.replace(tmp_path, checkpoint_path)
        if log is not None:
            log.save(checkpoint_path)
            log.summary("rf_dropo_checkpoint_path", checkpoint_path)

    def _load_rf_checkpoint(self, checkpoint_path):
        with open(checkpoint_path, "rb") as f:
            checkpoint = pickle.load(f)
        missing = [key for key in CHECKPOINT_REQUIRED_KEYS if key not in checkpoint]
        if missing:
            raise ValueError(f"RF-DROPO checkpoint is missing required keys: {missing}")
        return checkpoint

    # ------------------------------------------------------------------ #
    # Reset-based DROPO (reference method, Appendix D)
    # ------------------------------------------------------------------ #

    def optimize_dynamics_distribution(self,
                                       opt="cma",
                                       budget=1000,
                                       additive_variance=True,
                                       epsilon=1e-4,
                                       sample_size=100,
                                       now=1,
                                       learn_epsilon=False,
                                       normalize=True,
                                       logstdevs=True,
                                       clip_episode_length=None,
                                       wandb=None,
                                       run_path=None):
        """Run the original, reset-based DROPO.

        The simulator is set to every recorded intermediate state, which
        requires full state observability and a simulator supporting
        ``set_sim_state`` (e.g. MuJoCo).

        Returns:
            ``(best_phi, score, elapsed_seconds, learned_epsilon, mse)``.
        """
        log = WandbLogger(wandb)
        if self.t_length is None:
            raise ValueError("Reset-based DROPO needs t_length (lambda), e.g. RFDROPO(sim_env, t_length=1).")

        if clip_episode_length is not None:
            self.transitions = self.transitions[:clip_episode_length]
            self.T["terminals"][self.transitions[-1]] = True
            print(f"WARNING! clip_episode_length is being used. Actual episode length is {len(self.transitions)}")
        if not hasattr(self.sim_env, "set_sim_state"):
            print("WARNING! The environment has no set_sim_state method for resetting the sim configuration. "
                  "Make sure the initial state distribution is deterministic and fixed.")

        search_space, initial_phi, _ = self._build_search_space(normalize, logstdevs)
        log.record("initial_phi", initial_phi)
        print("Initial means and st.devs:\n---------------")
        print(self.pretty_print_bounds(initial_phi))

        if learn_epsilon:
            search_space.append(ng.p.Log(init=1e-3).set_bounds(lower=1e-15, upper=1e-1))
            epsilon = None

        instru = ng.p.Instrumentation(bounds=ng.p.Tuple(*search_space),
                                      sample_size=sample_size,
                                      epsilon=epsilon,
                                      additive_variance=additive_variance,
                                      learn_epsilon=learn_epsilon,
                                      normalize=normalize)
        optim = self._get_ng_optimizer(opt)(parametrization=instru, budget=budget, num_workers=now)

        start = time.time()
        log.config({"start_time": start})
        print("CMA population size:", optim.es.popsize)
        log.summary("CMA_pop_size", optim.es.popsize)

        if not self.sparse_mode:
            loss_function = self._L_target_given_phi_trajectories
            loss_function_parallel = self._L_target_given_phi_trajectories_parallel
        else:
            loss_function = self._L_target_given_phi
            loss_function_parallel = self._L_target_given_phi_parallel

        if now == 1:
            print("Optimization with a single worker")
            recommendation = optim.minimize(loss_function)
            self._output_results_dropo(initial_phi, recommendation, learn_epsilon, log, run_path, start, 0)
        else:
            print("Parallelization with num workers:", optim.num_workers)
            log.summary("budget_tot", budget)
            if self.sync_parall:
                budget_used = 0
                while budget_used < budget:
                    log.summary("budget_used", budget_used)
                    fit, X = [], []
                    while len(X) < optim.es.popsize:
                        solutions = []
                        curr_now = np.min([now, optim.es.popsize - len(X)])
                        for _ in range(curr_now):
                            solutions.append(optim.ask())
                            X.append(solutions[-1])
                        f_args = zip(range(now), [dict(item.kwargs) for item in solutions])
                        pool = Pool(processes=curr_now)
                        res = pool.map(loss_function_parallel, f_args)
                        pool.close()
                        pool.join()
                        fit.extend(res)
                    for x, r in zip(X, fit):
                        optim.tell(x, r)
                    recommendation = optim.recommend()
                    self._output_results_dropo(initial_phi, recommendation, learn_epsilon, log, run_path, start, budget_used)
                    budget_used += optim.es.popsize
            else:
                for u in range(budget // now):
                    log.summary("budget_used", u)
                    xs = [optim.ask() for _ in range(now)]
                    f_args = zip(range(now), [dict(item.kwargs) for item in xs])
                    pool = Pool(processes=now)
                    res = pool.map(loss_function_parallel, f_args)
                    pool.close()
                    pool.join()
                    for x, r in zip(xs, res):
                        optim.tell(x, r)
                    recommendation = optim.recommend()
                    self._output_results_dropo(initial_phi, recommendation, learn_epsilon, log, run_path, start, u)
            recommendation = optim.recommend()  # Final minimum found

        elapsed = time.time() - start

        bounds = recommendation.value[1]["bounds"]
        phi = bounds[:-1] if learn_epsilon else bounds
        learned_epsilon = bounds[-1] if learn_epsilon else None
        mse = self.MSE(self.get_means(phi)) if self.sparse_mode else self.MSE_trajectories(self.get_means(phi))

        return self._to_original_space(phi), loss_function(**recommendation.kwargs), elapsed, learned_epsilon, mse

    def _output_results_dropo(self, initial_phi, recommendation, learn_epsilon, log, run_path, start, i):
        bounds = recommendation.value[1]["bounds"]
        phi = bounds[:-1] if learn_epsilon else bounds
        if not self.sparse_mode:
            score = self._L_target_given_phi_trajectories(**recommendation.kwargs)
            mse = self.MSE_trajectories(self.get_means(phi))
        else:
            score = self._L_target_given_phi(**recommendation.kwargs)
            mse = self.MSE(self.get_means(phi))

        self._log_phi(log, phi, i + 1)
        log.log({"loss": score, "opt_iteration_i": i + 1})
        log.log({"mse": mse, "opt_iteration_i": i + 1})

        if run_path is not None:
            with open(os.path.join(run_path, "DROPO_output.txt"), "w", encoding="utf-8") as file:
                self.output_results(initial_phi, phi, self.sim_env.get_task(), score, time.time() - start, None, mse, file=file)
            np.save(os.path.join(run_path, "initial_phi.npy"), initial_phi)
            np.save(os.path.join(run_path, "best_phi.npy"), phi)
            config = log.config_dict()
            if config is not None:
                with open(os.path.join(run_path, "wandb_config.json"), "w") as file:
                    json.dump(config, file)

    def _L_target_given_phi_parallel(self, args):
        i, args = args
        np.random.seed(i + self.seed)
        return self._L_target_given_phi(**args)

    def _L_target_given_phi_trajectories_parallel(self, args):
        i, args = args
        np.random.seed(i + self.seed)
        return self._L_target_given_phi_trajectories(**args)

    def _forward_sim(self):
        if hasattr(self.sim_env.sim, "forward"):
            self.sim_env.sim.forward()
        else:
            raise ValueError("No forward() method found. This environment is not supported.")

    def _L_target_given_phi(self, bounds, sample_size=100, epsilon=1e-3, additive_variance=False,
                            learn_epsilon=False, normalize=False):
        """Reset-based DROPO objective for sparse transitions."""
        if learn_epsilon:
            epsilon = bounds[-1]
            bounds = bounds[:-1]
        if normalize:
            bounds = self._denormalize_bounds(bounds)

        sample = self.sample_truncnormal(bounds, sample_size * len(self.transitions))
        likelihood = 0
        for k, t in enumerate(self.transitions):
            target_ob_prime = self.T["next_observations"][t + self.t_length - 1]
            mapped_sample = []
            for ss in range(sample_size):
                self.sim_env.reset()
                self.sim_env.set_task(*sample[k * sample_size + ss])
                self.sim_env.set_sim_state(self.sim_env.get_full_mjstate(self.T["observations"][t], self._raw_mjstate))
                self._forward_sim()
                for j in range(t, t + self.t_length):
                    s_prime, _, _, _ = self.sim_env.step(self.T["actions"][j])
                mapped_sample.append(s_prime)
            mapped_sample = np.array(mapped_sample)

            if self.scaling:
                target_ob_prime = self.scaler.transform(target_ob_prime.reshape(1, -1))[0]
                mapped_sample = self.scaler.transform(mapped_sample)

            cov_matrix = np.cov(mapped_sample, rowvar=0)
            mean = np.mean(mapped_sample, axis=0)
            if additive_variance:
                cov_matrix = cov_matrix + np.diag(np.repeat(epsilon, mean.shape[0]))
            likelihood += multivariate_normal(mean=mean, cov=cov_matrix, allow_singular=True).logpdf(target_ob_prime)

        if np.isinf(likelihood):
            print("WARNING: infinite likelihood encountered.")
        return -1 * likelihood

    def _L_target_given_phi_trajectories(self, bounds, sample_size=100, additive_variance=False, epsilon=1e-3,
                                         normalize=False, learn_epsilon=False):
        """Reset-based DROPO objective for full trajectories."""
        if learn_epsilon:
            epsilon = bounds[-1]
            bounds = bounds[:-1]
        if normalize:
            bounds = self._denormalize_bounds(bounds)

        sample = self.sample_truncnormal(bounds, sample_size)
        r = self.sim_env.reset()
        mapped_sample_per_transition = np.zeros((len(self.transitions), sample_size, r.shape[0]), float)
        target_ob_prime_per_transition = np.zeros((len(self.transitions), r.shape[0]), float)

        lambda_steps = self.t_length
        effective_transitions = []
        first_pass = True

        for i in range(sample_size):
            self.sim_env.set_task(*sample[i])
            reset_next = True
            lambda_count = -1

            for k, t in enumerate(self.transitions):
                lambda_count += 1
                if lambda_count < 0 or lambda_count % lambda_steps != 0:
                    continue
                # Skip if any of the next lambda_steps transitions ends the episode
                for l in range(k, k + lambda_steps):
                    if self.T["terminals"][self.transitions[l]]:
                        reset_next = True
                        lambda_count = -1
                        break
                if lambda_count == -1:
                    continue
                if first_pass:
                    effective_transitions.append(k)

                ob = self.T["observations"][t]
                target_ob_prime = self.T["next_observations"][t + lambda_steps - 1]

                if reset_next:  # Initialize the simulator at the beginning of the episode
                    self.sim_env.reset()
                    self.sim_env.set_sim_state(self.sim_env.get_initial_mjstate(ob, self._raw_mjstate))
                    reset_next = False
                else:  # Set the simulator to the current real state
                    self.sim_env.set_sim_state(self.sim_env.get_full_mjstate(ob, self.sim_env.get_sim_state()))
                self._forward_sim()

                for j in range(t, t + lambda_steps):
                    s_prime, _, _, _ = self.sim_env.step(self.T["actions"][j])
                mapped_sample = np.array(s_prime)

                if self.scaling:
                    target_ob_prime = self.scaler.transform(target_ob_prime.reshape(1, -1))[0]
                    mapped_sample = self.scaler.transform(mapped_sample.reshape(1, -1))[0]

                mapped_sample_per_transition[k, i, :] = mapped_sample
                target_ob_prime_per_transition[k, :] = target_ob_prime
            first_pass = False

        likelihood = 0
        for k in effective_transitions:
            mapped_sample = mapped_sample_per_transition[k]
            target_ob_prime = target_ob_prime_per_transition[k]
            if self.clip_state is not None:
                mapped_sample = mapped_sample[:, :self.clip_state]
                target_ob_prime = target_ob_prime[:self.clip_state]

            cov_matrix = np.cov(mapped_sample, rowvar=0)
            mean = np.mean(mapped_sample, axis=0)
            if additive_variance:
                cov_matrix = cov_matrix + np.diag(np.repeat(epsilon, mean.shape[0]))
            likelihood += multivariate_normal(mean=mean, cov=cov_matrix, allow_singular=True).logpdf(target_ob_prime)

        if np.isinf(likelihood):
            print("WARNING: infinite likelihood encountered.")
        return -1 * likelihood

    def MSE(self, means):
        """Mean squared one-step state error with ``means`` as dynamics (sparse mode)."""
        distance = 0
        self.sim_env.set_task(*np.array(means))
        for t in self.transitions:
            target_ob_prime = self.T["observations"][t + 1]
            self.sim_env.set_sim_state(self.sim_env.get_full_mjstate(self.T["observations"][t], self._raw_mjstate))
            s_prime, _, _, _ = self.sim_env.step(self.T["actions"][t])
            mapped_sample = np.array([list(s_prime)])
            if self.scaling:
                mapped_sample = self.scaler.transform(mapped_sample)
                target_ob_prime = self.scaler.transform(target_ob_prime.reshape(1, -1))[0]
            distance += np.linalg.norm(target_ob_prime - mapped_sample[0, :]) ** 2
        return distance / len(self.transitions)

    def MSE_trajectories(self, means):
        """Mean squared one-step state error with ``means`` as dynamics (trajectory mode)."""
        distance = []
        self.sim_env.set_task(*np.array(means))
        reset_next = True
        for t in self.transitions:
            if self.T["terminals"][t]:
                reset_next = True
                continue
            target_s = self.T["observations"][t]
            target_s_prime = self.T["observations"][t + 1]
            if reset_next:
                self.sim_env.reset()
                self.sim_env.set_sim_state(self.sim_env.get_initial_mjstate(target_s, self._raw_mjstate))
                if hasattr(self.sim_env.sim, "forward"):
                    self.sim_env.sim.forward()
                elif hasattr(self.sim_env.sim.env.sim, "forward"):
                    self.sim_env.sim.env.sim.forward()
                else:
                    raise ValueError("No forward() method found. This environment is not supported.")
                reset_next = False
            else:
                self.sim_env.set_sim_state(self.sim_env.get_full_mjstate(target_s, self.sim_env.get_sim_state()))

            sim_s_prime, _, _, _ = self.sim_env.step(self.T["actions"][t])
            sim_s_prime = np.array(sim_s_prime)
            if self.scaling:
                sim_s_prime = self.scaler.transform(sim_s_prime.reshape(1, -1))[0]
                target_s_prime = self.scaler.transform(target_s_prime.reshape(1, -1))[0]
            distance.append(np.linalg.norm(sim_s_prime - target_s_prime) ** 2)
        return np.mean(distance)

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _distance(self, target, sim_state):
        if self.scaling:
            return np.linalg.norm(self.scaler.transform(target.reshape(1, -1)) - self.scaler.transform(sim_state.reshape(1, -1))) ** 2
        return np.linalg.norm(target - sim_state) ** 2

    def _get_ordered_n_trajectories(self, n=None):
        """Indexes of all the transitions of the first ``n`` trajectories."""
        arr = np.where(self.T["terminals"] == True)[0]  # noqa: E712
        arr = np.insert(-1, 1, arr)  # Insert first trajectory
        arr = arr[:-1]  # Remove last terminal state (no trajectory after it)
        arr = arr + 1  # A trajectory starts right after the previous one ends
        ts = arr[:n] if n is not None else list(arr)
        transitions = []
        for t in ts:
            duration = np.argmax(self.T["terminals"][t:])
            transitions.extend(range(t, t + duration + 1))
        return transitions

    def _get_subset_sparse_transitions(self, n):
        if self.t_length < 1:
            raise ValueError("Invalid lambda value")
        if n < 1:
            raise ValueError("Invalid number of transitions")
        valid_ts = []
        size = len(self.T["observations"])
        while len(valid_ts) < n:
            t = np.random.randint(0, size - self.t_length)
            if not any(self.T["terminals"][i] for i in range(t, t + self.t_length)):
                valid_ts.append(t)
        return valid_ts

    @staticmethod
    def _seconds_to_human_time(seconds):
        if seconds < 60:
            return str(round(seconds)) + "s"
        minutes = seconds / 60
        hours = int(minutes // 60)
        minutes = int(minutes % 60)
        return (str(hours) + "h " if hours > 0 else "") + str(minutes) + "m"

    @staticmethod
    def _get_ng_optimizer(opt_string):
        """Nevergrad optimizer by name.

        See https://facebookresearch.github.io/nevergrad/optimization.html#choosing-an-optimizer
        """
        opts = {
            "oneplusone": ng.optimizers.OnePlusOne,
            "bayesian": ng.optimizers.BO,
            "twopointsde": ng.optimizers.TwoPointsDE,
            "pso": ng.optimizers.PSO,
            "tbpsa": ng.optimizers.TBPSA,
            "random": ng.optimizers.RandomSearch,
            "meta": ng.optimizers.NGOpt,
            # Used in the paper (nevergrad 0.11). From nevergrad 1.0, `CMA` became a meta-optimizer
            # and the plain CMA-ES used by RF-DROPO is registered as `OldCMA`.
            "cma": ng.optimizers.registry.get("OldCMA", ng.optimizers.CMA),
        }
        if opt_string not in opts:
            raise NotImplementedError(f"Optimizer '{opt_string}' not found. Available: {sorted(opts)}")
        return opts[opt_string]

    def _log_phi(self, log, phi, i):
        names = self._parameter_names()
        if names is None:
            return
        phi = self._to_original_space(phi)
        for k, (mean, stdev) in enumerate(zip(self.get_means(phi), self.get_stdevs(phi))):
            log.log({names[k] + "_MEAN": mean, "opt_iteration_i": i})
            log.log({names[k] + "_STDEV": stdev, "opt_iteration_i": i})

    def output_results(self, initial_phi, phi, gt, best_score, elapsed, horizon, mse, file=None):
        print("\n-----------", file=file)
        print("RESULTS\n", file=file)
        print("GROUND TRUTH dynamics parameters:", gt, "\n", file=file)
        print("Initial means and st.devs:\n---------------", file=file)
        print(self.pretty_print_bounds(initial_phi), "\n", file=file)
        print("Best means and st.devs:\n---------------", file=file)
        print(self.pretty_print_bounds(self._to_original_space(phi)), "\n", file=file)
        print("Best score (log likelihood):", best_score, file=file)
        print("MSE:", mse, file=file)
        print("Elapsed:", round(elapsed / 60, 4), "min", file=file)
        print("Horizon:", horizon, file=file)

