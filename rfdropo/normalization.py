"""Mapping between the normalized CMA-ES search space and dynamics parameters.

RF-DROPO searches the distribution parameters phi = [mean_1, std_1, ...] in a
normalized space where every entry lies in [0, NORMALIZED_WIDTH]. Means are
mapped linearly onto [min_task, max_task]; standard deviations are mapped onto
[std_min, width / 4], in log space when ``logstdevs`` is True (the default
used in the paper).

These helpers reproduce the mapping used inside :class:`rfdropo.RFDROPO`, so
a phi saved in normalized form can be converted without building an optimizer.
"""
import numpy as np

NORMALIZED_WIDTH = 4


def phi_bounds(min_task, max_task):
    """Return an array of shape (d, 2, 2) with [[mean_lo, mean_hi], [std_lo, std_hi]] per parameter."""
    min_task = np.asarray(min_task, dtype=float)
    max_task = np.asarray(max_task, dtype=float)
    if min_task.shape != max_task.shape or min_task.ndim != 1:
        raise ValueError("min_task and max_task must be 1D arrays of the same length.")
    bounds = np.empty((len(min_task), 2, 2), float)
    for i in range(len(min_task)):
        width = max_task[i] - min_task[i]
        initial_std = width / 8
        bounds[i, 0, 0] = min_task[i]
        bounds[i, 0, 1] = max_task[i]
        bounds[i, 1, 0] = np.min([0.00001, initial_std - 1e-5])
        bounds[i, 1, 1] = width / 4
    return bounds


def _check_phi(phi, bounds):
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 1 or len(phi) != 2 * len(bounds):
        raise ValueError(f"phi must have length {2 * len(bounds)} (mean and std per parameter), got shape {phi.shape}.")
    return phi


def denormalize_phi(phi, min_task, max_task, logstdevs=True):
    """Map a normalized phi to means and standard deviations in parameter units."""
    bounds = phi_bounds(min_task, max_task)
    phi = _check_phi(phi, bounds)
    out = []
    for i in range(len(bounds)):
        norm_mean, norm_std = phi[2 * i], phi[2 * i + 1]
        (m_lo, m_hi), (s_lo, s_hi) = bounds[i]
        mean = (norm_mean * (m_hi - m_lo)) / NORMALIZED_WIDTH + m_lo
        if logstdevs:
            std = s_lo * ((s_hi / s_lo) ** (norm_std / NORMALIZED_WIDTH))
        else:
            std = (norm_std * (s_hi - s_lo)) / NORMALIZED_WIDTH + s_lo
        out.extend([mean, std])
    return out


def normalize_phi(phi, min_task, max_task, logstdevs=True):
    """Inverse of :func:`denormalize_phi`."""
    bounds = phi_bounds(min_task, max_task)
    phi = _check_phi(phi, bounds)
    out = []
    for i in range(len(bounds)):
        mean, std = phi[2 * i], phi[2 * i + 1]
        (m_lo, m_hi), (s_lo, s_hi) = bounds[i]
        norm_mean = (mean - m_lo) / (m_hi - m_lo) * NORMALIZED_WIDTH
        if logstdevs:
            norm_std = (NORMALIZED_WIDTH / np.log(s_hi / s_lo)) * np.log(std / s_lo)
        else:
            norm_std = (std - s_lo) / (s_hi - s_lo) * NORMALIZED_WIDTH
        out.extend([norm_mean, norm_std])
    return out
