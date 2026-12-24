"""Horizon scheduling for the RF-DROPO objective (Sec. 4.3 of the paper).

RF-DROPO replays a single real trajectory of T transitions in simulation
without intermediate resets. Long open-loop rollouts diverge quickly while the
dynamics distribution is still far from the real system, so the objective
first considers only the first transitions, and the horizon tau grows during
the optimization: short horizons give more local, less confounded matching
signals early on, acting as a curriculum over trajectory length.

A discount-factor schedule is also provided. It is an experimental ablation
and is NOT used for the paper's results.
"""
import numpy as np

VALID_SCHEDULES = ("horizon", "none", "discount", "horizon_discount")


def horizon_schedule(i, M, T, alpha=1.0):
    """Horizon tau(i): number of transitions in the objective at iteration ``i``.

    Eq. 4 of the paper:  tau(i) = T * (1 - exp(-i * alpha * 2 * ln(10) / M)).

    With ``alpha = 1`` (the paper's default) the horizon reaches 90% of the
    trajectory at half of the optimization. The result is truncated to an
    integer and is at least 1.

    Args:
        i: optimization iteration, 0 <= i < M.
        M: total number of optimization iterations.
        T: number of transitions in the real trajectory.
        alpha: horizon-growth rate, alpha > 0.
    """
    tau = T * (1 - np.exp(-i * alpha * 2 * np.log(10) / M))
    return max(1, int(tau))


def discount_schedule(i, M, gamma_min=0.98, gamma_alpha=1.0):
    """Discount factor gamma(i) at iteration ``i`` (experimental ablation).

    gamma(i) = 1 - (1 - gamma_min) * exp(-i * gamma_alpha * 2 * ln(10) / M),
    clipped to [gamma_min, 1].
    """
    if M <= 0:
        raise ValueError("M must be positive.")
    if i < 0:
        raise ValueError("i must be non-negative.")
    gamma = 1.0 - (1.0 - gamma_min) * np.exp(-i * gamma_alpha * (2.0 * np.log(10.0) / M))
    return float(np.clip(gamma, gamma_min, 1.0))


def discount_weights(n_steps, gamma, normalize=False):
    """Per-transition weights w_t = gamma^t, optionally rescaled to mean 1.

    With ``gamma = 1`` (horizon scheduling) all transitions have weight 1.
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")
    weights = gamma ** np.arange(n_steps, dtype=float)
    if normalize:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            raise ValueError(f"Sum of discount weights must be positive, got {w_sum}.")
        weights = n_steps * weights / w_sum
    return weights
