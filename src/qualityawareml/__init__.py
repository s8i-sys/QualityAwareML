"""QualityAwareML: reproducible sensor-reliability benchmarks on UCI Air Quality."""

from .data import COLUMNS, SENSORS, TARGET, load, parse_csv, split, verify
from .models import MODELS, Estimator, outage_streak, reliability_flag
from .pipeline import reproduce

__version__ = "1.0.0"

__all__ = [
    "COLUMNS",
    "MODELS",
    "SENSORS",
    "TARGET",
    "Estimator",
    "__version__",
    "load",
    "outage_streak",
    "parse_csv",
    "reliability_flag",
    "reproduce",
    "split",
    "verify",
]
