"""RF-DROPO: Reset-Free Domain Randomization Off-Policy Optimization."""
from .rfdropo import RFDROPO
from .normalization import denormalize_phi, normalize_phi
from .schedules import discount_schedule, discount_weights, horizon_schedule

__version__ = "1.0.0"

__all__ = ["RFDROPO", "normalize_phi", "denormalize_phi", "horizon_schedule", "discount_schedule", "discount_weights", "__version__"]
