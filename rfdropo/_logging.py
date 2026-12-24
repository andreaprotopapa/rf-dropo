"""Optional Weights & Biases logging.

RF-DROPO accepts the ``wandb`` module (or ``None``). Every call goes through
this wrapper so that the algorithm runs unchanged without wandb, or with a
stand-in object that only implements part of the wandb API.
"""
import os


class WandbLogger:
    def __init__(self, wandb=None):
        self.wandb = wandb

    @property
    def _run(self):
        return getattr(self.wandb, "run", None) if self.wandb is not None else None

    @property
    def _config(self):
        return getattr(self.wandb, "config", None) if self.wandb is not None else None

    def summary(self, key, value):
        if self._run is not None:
            self._run.summary[key] = value

    def config(self, values):
        if self._config is not None:
            self._config.update(values, allow_val_change=True)

    def record(self, key, value):
        """Store ``value`` both in the run summary and in the run config."""
        self.summary(key, value)
        self.config({key: value})

    def log(self, values):
        if self._run is not None:
            self.wandb.log(values)

    def save(self, path):
        if self._run is not None:
            self.wandb.save(path, base_path=os.path.dirname(path), policy="now")

    def config_dict(self):
        if self._config is not None and hasattr(self._config, "as_dict"):
            return self._config.as_dict()
        return None

    def config_value(self, key):
        """Read a value previously stored in the run config (used to resume)."""
        if self._config is None:
            raise ValueError(
                f"Resuming from best_phi.npy needs the wandb run config ('{key}'). "
                "Pass the resumed wandb run, or resume from an RF-DROPO checkpoint file."
            )
        return getattr(self._config, key)
