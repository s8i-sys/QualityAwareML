"""Same-hour CO estimation. All learned transformations live in fit()."""
import numpy as np
from sklearn.linear_model import Ridge

from .data import SENSORS
from .stress import WEEK

MODELS = ["median", "carry", "augmented"]


def outage_streak(x):
    """Return consecutive hours where all five sensor channels are unavailable."""
    if list(x.columns) != SENSORS:
        raise ValueError("Only the five ordered sensor measurements are permitted")
    all_missing = x.isna().all(axis=1).to_numpy()
    streaks = np.zeros(len(x), dtype=int)
    run_len = 0
    for i, missing in enumerate(all_missing):
        run_len = run_len + 1 if missing else 0
        streaks[i] = run_len
    return streaks


def reliability_flag(x, max_outage_hours=3):
    """Flag predictions when all five channels have been unavailable for > max_outage_hours."""
    if max_outage_hours < 0:
        raise ValueError("max_outage_hours must be nonnegative")
    return outage_streak(x) > max_outage_hours


class Estimator:
    def __init__(self, method, settings):
        if method not in MODELS:
            raise ValueError(method)
        self.method = method
        self.settings = settings

    def repair(self, x):
        if self.method != "median":
            x = x.ffill(limit=self.settings["carry_hours"])
        return x.fillna(self.median)

    def design(self, x):
        if list(x.columns) != SENSORS:
            raise ValueError("Only the five ordered sensor measurements are permitted")
        values = (self.repair(x) - self.median) / self.iqr
        angle = 2 * np.pi * x.index.hour / 24
        features = [values, np.sin(angle), np.cos(angle)]
        if self.method != "median":
            features.append(x.isna().astype(float))
        return np.column_stack(features)

    def _replicas(self, x):
        yield x
        if self.method == "augmented":
            cfg = self.settings
            rng = np.random.default_rng(cfg["augmentation_seed"])
            for _ in range(cfg["augmentation_copies"]):
                # Each synthetic week has its own persistent offset per sensor.
                bound = cfg["augmentation_offset_iqr"]
                offsets = rng.uniform(-bound, bound, ((len(x) + WEEK - 1) // WEEK, x.shape[1]))
                shifted = x + offsets[np.arange(len(x)) // WEEK] * self.iqr.to_numpy()
                yield shifted.mask(rng.random(x.shape) < cfg["augmentation_dropout"])

    def fit(self, x, y):
        if not x.index.equals(y.index):
            raise ValueError("Mismatched timestamps")
        self.median = x.median()
        self.iqr = x.quantile(0.75) - x.quantile(0.25)
        if not (self.iqr > 0).all():
            raise ValueError("Missing or constant training channel")
        valid = y.notna().to_numpy()
        matrices = [self.design(replica)[valid] for replica in self._replicas(x)]
        # Preserve the regularization per original training observation.
        self.regressor = Ridge(alpha=self.settings["ridge_alpha"] * len(matrices))
        self.regressor.fit(np.vstack(matrices), np.tile(y[valid], len(matrices)))
        return self

    def predict(self, x):
        return self.regressor.predict(self.design(x))
