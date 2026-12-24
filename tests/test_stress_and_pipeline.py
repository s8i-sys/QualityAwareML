"""Tests for paired corruption scenarios, config validation, and end-to-end pipeline."""
import json
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qualityawareml.data import SENSORS
from qualityawareml.pipeline import reproduce, validate
from qualityawareml.stress import WEEK, corrupt


def _clean_sensors(n=WEEK * 2):
    idx = pd.date_range("2005-01-01", periods=n, freq="h", name="hour")
    data = {col: np.full(n, 1000.0 + 50.0 * i) for i, col in enumerate(SENSORS)}
    return pd.DataFrame(data, index=idx), pd.Series(200.0, index=SENSORS)


def test_corruption_is_deterministic_and_non_mutating():
    x, iqr = _clean_sensors()
    snap = x.copy()
    level = {"dropout": 0.25, "outage_hours": 24, "drift_iqr": 0.75}

    c1 = corrupt(x, "mixed", level, seed=11, iqr=iqr, max_outage=72)
    c2 = corrupt(x, "mixed", level, seed=11, iqr=iqr, max_outage=72)
    pd.testing.assert_frame_equal(x, snap)
    pd.testing.assert_frame_equal(c1, c2)


def test_mixed_reuses_exact_dropout_mask_and_drift_ramp_for_same_seed():
    x, iqr = _clean_sensors()
    level = {"dropout": 0.30, "outage_hours": 24, "drift_iqr": 1.0}

    c_drop = corrupt(x, "dropout", level, seed=23, iqr=iqr, max_outage=72)
    c_drift = corrupt(x, "drift", level, seed=23, iqr=iqr, max_outage=72)
    c_mixed = corrupt(x, "mixed", level, seed=23, iqr=iqr, max_outage=72)

    pd.testing.assert_frame_equal(c_drop.isna(), c_mixed.isna())
    observed = c_mixed.notna()
    np.testing.assert_allclose(c_mixed.to_numpy()[observed.to_numpy()], c_drift.to_numpy()[observed.to_numpy()])


def test_outage_creates_exact_weekly_all_channel_block():
    x, iqr = _clean_sensors(WEEK * 3)
    level = {"dropout": 0.1, "outage_hours": 24, "drift_iqr": 0.25}
    c_out = corrupt(x, "outage", level, seed=37, iqr=iqr, max_outage=72)
    # 3 full weeks => 3 blocks of 24 hours across all 5 channels
    missing_rows = c_out.isna().all(axis=1)
    assert int(missing_rows.sum()) == 3 * 24
    assert (c_out.isna().any(axis=1) == missing_rows).all()


def test_config_validation_rejects_bad_configs():
    cfg = tomllib.loads(Path("configs/study.toml").read_text())
    validate(cfg)

    dup_seeds = deepcopy(cfg)
    dup_seeds["experiment"]["seeds"] = [11, 11]
    with pytest.raises(ValueError, match="distinct nonnegative seeds"):
        validate(dup_seeds)

    bad_sc = deepcopy(cfg)
    bad_sc["experiment"]["scenarios"] = ["unknown"]
    with pytest.raises(ValueError, match="Invalid scenarios"):
        validate(bad_sc)

    bad_levels = deepcopy(cfg)
    bad_levels["levels"] = {"high": cfg["levels"]["high"], "low": cfg["levels"]["low"]}
    with pytest.raises(ValueError, match="low, medium and high"):
        validate(bad_levels)


def test_reproduce_smoke_writes_expected_artifacts(tmp_path):
    base_text = Path("configs/study.toml").read_text()
    smoke_out = tmp_path / "out"
    smoke_cfg = base_text.replace(
        'seeds = [11, 23, 37, 41, 53, 67, 71, 83, 97, 109]',
        'seeds = [11, 23]',
    ).replace(
        'output = "artifacts"',
        f'output = "{smoke_out.as_posix()}"',
    )
    cfg_path = tmp_path / "smoke.toml"
    cfg_path.write_text(smoke_cfg)

    reproduce(cfg_path)

    expected = [
        "study.toml", "audit.json", "run.json",
        "runs.csv", "summary.csv", "reliability_runs.csv", "reliability.csv",
        "monthly.csv", "worst.csv",
        "stress.png", "history.png", "failures.png", "reliability.png", "dashboard.html",
    ]
    for fname in expected:
        p = smoke_out / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty {fname}"

    audit = json.loads((smoke_out / "audit.json").read_text())
    assert audit["hours"] == 9357
    assert audit["padding_rows"] == 114
    html = (smoke_out / "dashboard.html").read_text()
    assert "__STUDY_DATA__" not in html
    assert '"summary":[' in html
    assert '"reliability":[' in html
