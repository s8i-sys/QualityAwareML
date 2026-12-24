"""Integration tests for real UCI data validation, reproducibility, and dashboard bundle."""
import json
import re
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from qualityawareml import SENSORS, TARGET, load, reproduce, split


def _write_fast_config(tmp_path, out_dir):
    base_text = Path("configs/study.toml").read_text()
    cfg_text = base_text.replace(
        "seeds = [11, 23, 37, 41, 53, 67, 71, 83, 97, 109]",
        "seeds = [11, 23]",
    ).replace(
        'output = "artifacts"',
        f'output = "{out_dir.as_posix()}"',
    )
    cfg_path = tmp_path / f"{out_dir.name}.toml"
    cfg_path.write_text(cfg_text)
    return cfg_path


def test_real_uci_archive_audit_and_chronological_splits():
    cfg = tomllib.loads(Path("configs/study.toml").read_text())
    frame, audit = load(cfg["source"])

    assert audit["hours"] == 9357
    assert audit["padding_rows"] == 114
    assert not (frame == -200).any().any()
    assert frame["T"].min() == pytest.approx(-1.9)
    assert audit["sentinel_counts"][TARGET] == 1683
    for sensor in SENSORS:
        assert audit["sentinel_counts"][sensor] == 366

    parts = split(frame, **cfg["split"])
    assert len(parts["train"]) == 5646
    assert len(parts["validation"]) == 1464
    assert len(parts["test"]) == 2247
    assert int(parts["train"][TARGET].count()) == 4207
    assert int(parts["validation"][TARGET].count()) == 1319
    assert int(parts["test"][TARGET].count()) == 2148
    assert parts["train"].index.max() < parts["validation"].index.min()
    assert parts["validation"].index.max() < parts["test"].index.min()


def test_reproduce_is_bit_for_bit_deterministic_and_train_only_stats(tmp_path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    reproduce(_write_fast_config(tmp_path, out_a))
    reproduce(_write_fast_config(tmp_path, out_b))

    for fname in [
        "audit.json",
        "reliability.csv",
        "reliability_runs.csv",
        "monthly.csv",
        "worst.csv",
    ]:
        assert (out_a / fname).read_bytes() == (out_b / fname).read_bytes(), f"Non-deterministic {fname}"

    # summary.csv and runs.csv include wall-clock predict_ms; all metric columns must be exact.
    for fname in ["summary.csv", "runs.csv"]:
        df_a = pd.read_csv(out_a / fname)
        df_b = pd.read_csv(out_b / fname)
        assert (df_a["predict_ms"] > 0).all() and (df_b["predict_ms"] > 0).all()
        pd.testing.assert_frame_equal(
            df_a.drop(columns=["predict_ms"]),
            df_b.drop(columns=["predict_ms"]),
            check_exact=True,
        )

    # Verify manifest training stats match pure training split (zero val/test leakage)
    cfg = tomllib.loads(Path("configs/study.toml").read_text())
    parts = split(load(cfg["source"])[0], **cfg["split"])
    train = parts["train"]
    manifest = json.loads((out_a / "run.json").read_text())

    assert manifest["high_co_threshold"] == pytest.approx(float(train[TARGET].quantile(0.90)))
    assert manifest["outage_flag_hours"] == 3
    for col in SENSORS:
        assert manifest["train_median"][col] == pytest.approx(float(train[col].median()))
        expected_iqr = float(train[col].quantile(0.75) - train[col].quantile(0.25))
        assert manifest["train_iqr"][col] == pytest.approx(expected_iqr)

    # Verify embedded dashboard JSON parses cleanly and contains all required tables
    html = (out_a / "dashboard.html").read_text()
    match = re.search(r"const DATA = (\{.*?\});\n", html)
    assert match is not None
    payload = json.loads(match.group(1))
    assert payload["flag_hours"] == 3
    assert len(payload["reliability"]) > 0
    assert len(payload["reliability_runs"]) > 0
    assert set(payload["scenarios"]) == {"dropout", "outage", "drift", "mixed"}

    # Verify selective coverage bounds in reliability.csv
    rel = pd.read_csv(out_a / "reliability.csv")
    assert ((rel["coverage"] > 0.0) & (rel["coverage"] <= 1.0)).all()
    assert ((rel["high_co_missed_rate"] >= 0.0) & (rel["high_co_missed_rate"] <= 1.0)).all()
