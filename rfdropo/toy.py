"""A minimal vectorized environment showing the interface RF-DROPO expects.

``ToyMassSpringDamperVecEnv`` simulates ``num_envs`` one-dimensional
mass-spring-damper systems in parallel. Its dynamics parameters are the mass
and the damping coefficient. It is used by the tests and by
``examples/toy_example.py``; real use cases wrap a simulator (SOFA, Genesis,
MuJoCo...) behind the same methods.
"""
import numpy as np


class ToyMassSpringDamperVecEnv:
    """Vectorized 1D mass-spring-damper.

    State: ``[position, velocity]``. Action: a scalar force.
    Dynamics parameters (the "task"): ``[mass, damping]``.
    """

    dyn_ind_to_name = {0: "mass", 1: "damping"}

    def __init__(self, num_envs=1, task=(1.0, 0.5), stiffness=1.0, dt=0.05, initial_state=(1.0, 0.0)):
        self.num_envs = num_envs
        self.stiffness = stiffness
        self.dt = dt
        self.initial_state = np.asarray(initial_state, dtype=float)
        self.tasks = np.tile(np.asarray(task, dtype=float), (num_envs, 1))
        self.state = None

    # Gym VecEnv API

    def reset(self):
        self.state = np.tile(self.initial_state, (self.num_envs, 1))
        return self.state.copy()

    def step(self, actions):
        actions = np.asarray(actions, dtype=float).reshape(self.num_envs, -1)
        mass, damping = self.tasks[:, 0], self.tasks[:, 1]
        pos, vel = self.state[:, 0], self.state[:, 1]
        acc = (actions[:, 0] - self.stiffness * pos - damping * vel) / mass
        vel = vel + self.dt * acc
        pos = pos + self.dt * vel
        self.state = np.stack([pos, vel], axis=1)
        rewards = np.zeros(self.num_envs)
        dones = np.zeros(self.num_envs, dtype=bool)
        return self.state.copy(), rewards, dones, [{} for _ in range(self.num_envs)]

    def get_attr(self, name):
        return [getattr(self, name) for _ in range(self.num_envs)]

    # Interface used by RF-DROPO

    def get_task(self):
        """Current dynamics parameters, one row per sub-environment."""
        return self.tasks.copy()

    def set_task(self, tasks):
        """Set dynamics parameters, shape ``(num_envs, n_params)``."""
        self.tasks = np.asarray(tasks, dtype=float).reshape(self.num_envs, -1).copy()

    def get_task_search_bounds(self):
        """Search interval ``(min_task, max_task)`` of each dynamics parameter."""
        return np.array([0.5, 0.1]), np.array([2.0, 1.0])

    def get_task_lower_bound(self, i):
        """Hard lower bound used when sampling parameter ``i``."""
        return [0.05, 0.0][i]

    def get_task_upper_bound(self, i):
        return [10.0, 5.0][i]


def collect_trajectory(task=(1.2, 0.4), n_steps=50, seed=0, **env_kwargs):
    """Roll out random forces on a single system with the given ``task``.

    Returns a dataset in the format expected by ``RFDROPO.set_offline_dataset``.
    Uses its own random generator, so the global numpy seed is not consumed.
    """
    rng = np.random.default_rng(seed)
    env = ToyMassSpringDamperVecEnv(num_envs=1, task=task, **env_kwargs)
    obs = env.reset()[0]
    observations, next_observations, actions = [], [], []
    for _ in range(n_steps):
        action = rng.uniform(-1.0, 1.0, size=1)
        next_obs = env.step(action[np.newaxis, :])[0][0]
        observations.append(obs)
        next_observations.append(next_obs)
        actions.append(action)
        obs = next_obs
    terminals = np.zeros(n_steps, dtype=bool)
    terminals[-1] = True
    return {
        "observations": np.array(observations),
        "next_observations": np.array(next_observations),
        "actions": np.array(actions),
        "terminals": terminals,
    }
