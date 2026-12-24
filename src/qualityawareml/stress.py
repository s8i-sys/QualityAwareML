"""Paired stress designs. All severities use the same base draws per seed."""
import numpy as np

WEEK = 168


def corrupt(x, scenario, level, seed, iqr, max_outage):
    if scenario not in {"dropout", "outage", "drift", "mixed"}:
        raise ValueError(scenario)
    # Independent streams ensure that the mixed condition reuses both single stresses.
    drop, outage, drift = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    changed = x.copy()
    if scenario in {"drift", "mixed"}:
        signs = drift.choice([-1, 1], size=x.shape[1])
        ramp = np.linspace(0, level["drift_iqr"], len(x))
        changed += np.outer(ramp, signs * iqr.to_numpy())
    if scenario in {"dropout", "mixed"}:
        changed = changed.mask(drop.random(x.shape) < level["dropout"])
    if scenario == "outage":
        for week in range(0, len(x), WEEK):
            start = week + outage.integers(0, WEEK - max_outage + 1)
            changed.iloc[start:start + level["outage_hours"]] = np.nan
    return changed
