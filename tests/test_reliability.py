"""Tests for outage-aware reliability flagging, causality, and selective metrics."""
import numpy as np
import pandas as pd
import pytest

from qualityawareml.data import SENSORS, TARGET
from qualityawareml.experiment import selective_metrics
from qualityawareml.models import outage_streak, reliability_flag


def _sensor_frame(n=20):
    idx = pd.date_range("2005-01-01", periods=n, freq="h", name="hour")
    return pd.DataFrame({col: np.full(n, 1000.0) for col in SENSORS}, index=idx)


def test_outage_flag_requires_all_five_channels_for_more_than_three_hours():
    x = _sensor_frame(16)
    # 5-hour all-channel outage at indices 2..6 (streaks 1,2,3,4,5 -> flag at 5,6)
    x.iloc[2:7] = np.nan
    # Recovery at 7 resets streak; then exact 3-hour all-channel outage at 8..10 -> NOT flagged
    x.iloc[8:11] = np.nan
    # 4 of 5 channels missing for 5 hours at 11..15 -> NOT flagged
    x.iloc[11:16, :4] = np.nan

    streaks = outage_streak(x)
    assert streaks.tolist() == [0, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 0, 0, 0, 0, 0]

    flagged = reliability_flag(x, max_outage_hours=3)
    expected = [False] * 5 + [True, True] + [False] * 9
    assert flagged.tolist() == expected


def test_outage_flag_is_strictly_causal_and_blocks_invalid_schema():
    x = _sensor_frame(12)
    x.iloc[1:4] = np.nan  # 3h outage (not flagged)
    flag_orig = reliability_flag(x, max_outage_hours=3)

    # Extend outage into the future (index 4..9); hours 0..3 must remain unchanged.
    x_future = x.copy()
    x_future.iloc[4:10] = np.nan
    flag_future = reliability_flag(x_future, max_outage_hours=3)
    np.testing.assert_array_equal(flag_orig[:4], flag_future[:4])
    assert flag_future[4] is np.bool_(True)

    # Extra reference-analyzer column must be rejected.
    bad = x.copy()
    bad["CO(GT)"] = 1.0
    with pytest.raises(ValueError, match="five ordered sensor"):
        reliability_flag(bad, max_outage_hours=3)

    with pytest.raises(ValueError, match="nonnegative"):
        reliability_flag(x, max_outage_hours=-1)


def test_selective_metrics_tracks_coverage_error_reduction_and_missed_high_co():
    idx = pd.date_range("2005-01-01", periods=8, freq="h", name="hour")
    # 7 labeled hours (index 3 unlabeled), 3 high-CO hours (>= 4.0) at indices 1, 5, 6
    y = pd.Series([1.0, 5.0, 2.0, np.nan, 1.5, 6.0, 4.5, 2.0], index=idx, name=TARGET)
    pred = np.array([1.2, 4.5, 2.1, 2.0, 1.5, 2.0, 2.0, 2.2])
    # Flag indices 5 and 6 (bad errors on two high-CO outage hours) and unlabeled index 3
    flagged = np.array([False, False, False, True, False, True, True, False])

    m = selective_metrics(y, pred, flagged, high_co=4.0)

    assert m["n_total"] == 7
    assert m["n_kept"] == 5
    assert m["n_flagged"] == 2
    assert m["coverage"] == pytest.approx(5 / 7)
    assert m["flagged_rate"] == pytest.approx(2 / 7)
    assert m["high_co_total"] == 3
    assert m["high_co_missed"] == 2
    assert m["high_co_kept"] == 1
    assert m["high_co_missed_rate"] == pytest.approx(2 / 3)

    # Selective errors computed strictly on kept labeled indices [0, 1, 2, 4, 7]
    kept_err = np.abs(pred[[0, 1, 2, 4, 7]] - y.to_numpy()[[0, 1, 2, 4, 7]])
    all_err = np.abs(pred[[0, 1, 2, 4, 5, 6, 7]] - y.to_numpy()[[0, 1, 2, 4, 5, 6, 7]])
    assert m["mae_selective"] == pytest.approx(kept_err.mean())
    assert m["mae_before"] == pytest.approx(all_err.mean())
    assert m["mae_change"] == pytest.approx(kept_err.mean() - all_err.mean())
    assert m["mae_change"] < 0
    assert m["mae_flagged"] == pytest.approx(np.mean([4.0, 2.5]))


def test_selective_metrics_handles_zero_flagged_hours():
    idx = pd.date_range("2005-01-01", periods=4, freq="h", name="hour")
    y = pd.Series([1.0, 2.0, 4.0, 3.0], index=idx, name=TARGET)
    pred = np.array([1.1, 2.2, 3.5, 2.9])
    flagged = np.zeros(4, dtype=bool)

    m = selective_metrics(y, pred, flagged, high_co=3.5)
    assert m["coverage"] == pytest.approx(1.0)
    assert m["n_flagged"] == 0
    assert m["mae_change"] == pytest.approx(0.0)
    assert m["rmse_change"] == pytest.approx(0.0)
    assert m["high_co_missed"] == 0
    assert np.isnan(m["mae_flagged"])
