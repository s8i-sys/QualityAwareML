"""Tests preventing data leakage and validating quality-aware preprocessing."""
import numpy as np
import pandas as pd
import pytest

from qualityawareml.data import SENSORS, TARGET
from qualityawareml.models import MODELS, Estimator

SETTINGS = {
    "ridge_alpha": 5.0,
    "carry_hours": 3,
    "augmentation_seed": 42,
    "augmentation_copies": 4,
    "augmentation_dropout": 0.2,
    "augmentation_offset_iqr": 0.4,
}


def _synthetic_series(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2004-04-01", periods=n, freq="h", name="hour")
    base = np.sin(2 * np.pi * np.arange(n) / 24)
    x = pd.DataFrame(
        {col: 1000.0 + 150.0 * base + rng.normal(0, 40.0 + 10.0 * i, n) for i, col in enumerate(SENSORS)},
        index=idx,
    )
    y = pd.Series(2.0 + 0.004 * (x[SENSORS[0]] - 1000.0) + rng.normal(0, 0.2, n), index=idx, name=TARGET)
    x.iloc[20:23, 0] = np.nan
    y.iloc[50:55] = np.nan
    return x, y


@pytest.mark.parametrize("method", MODELS)
def test_preprocessing_and_fit_do_not_leak_test_data(method):
    x, y = _synthetic_series(360, seed=1)
    x_train, y_train = x.iloc[:240], y.iloc[:240]
    x_test = x.iloc[240:].copy()

    m1 = Estimator(method, SETTINGS).fit(x_train, y_train)
    pred_1 = m1.predict(x_test)

    # Perturb the second half of test severely; training statistics & earlier predictions must be identical.
    x_test_shifted = x_test.copy()
    x_test_shifted.iloc[60:] += 9999.0
    m2 = Estimator(method, SETTINGS).fit(x_train, y_train)
    pred_2 = m2.predict(x_test_shifted)

    pd.testing.assert_series_equal(m1.median, m2.median)
    pd.testing.assert_series_equal(m1.iqr, m2.iqr)
    np.testing.assert_allclose(m1.regressor.coef_, m2.regressor.coef_)
    np.testing.assert_allclose(pred_1[:60], pred_2[:60])


@pytest.mark.parametrize("method", MODELS)
def test_carry_and_design_are_strictly_causal_no_future_leakage(method):
    x, y = _synthetic_series(300, seed=2)
    model = Estimator(method, SETTINGS).fit(x.iloc[:200], y.iloc[:200])

    x_eval = x.iloc[200:].copy()
    x_eval.iloc[10:15, 1] = np.nan  # 5-hour gap around hour 10..14

    x_future_corrupted = x_eval.copy()
    x_future_corrupted.iloc[13:] = 99999.0  # change future timestamps starting at 13

    pred_orig = model.predict(x_eval)
    pred_future = model.predict(x_future_corrupted)
    # Predictions strictly before index 13 must be bit-for-bit identical.
    np.testing.assert_allclose(pred_orig[:13], pred_future[:13])


def test_carry_limit_and_missingness_indicators():
    x, y = _synthetic_series(260, seed=3)
    model_med = Estimator("median", SETTINGS).fit(x.iloc[:200], y.iloc[:200])
    model_carry = Estimator("carry", SETTINGS).fit(x.iloc[:200], y.iloc[:200])

    x_eval = x.iloc[200:220].copy()
    anchor = x_eval.iloc[4, 0]
    x_eval.iloc[5:10, 0] = np.nan  # 5-hour gap: first 3 hours carry, last 2 fall back to train median

    repaired_med = model_med.repair(x_eval)
    repaired_carry = model_carry.repair(x_eval)

    # Median fills immediately with training median
    assert np.allclose(repaired_med.iloc[5:10, 0], model_med.median.iloc[0])
    # Carry holds anchor for carry_hours=3, then falls back to training median
    assert np.allclose(repaired_carry.iloc[5:8, 0], anchor)
    assert np.allclose(repaired_carry.iloc[8:10, 0], model_carry.median.iloc[0])

    # Missingness flags in design matrix reflect raw pre-imputation NaNs for all 5 gap hours
    design_carry = model_carry.design(x_eval)
    assert design_carry.shape[1] == len(SENSORS) + 2 + len(SENSORS)
    s1_flag_col = len(SENSORS) + 2
    assert np.all(design_carry[5:10, s1_flag_col] == 1.0)
    assert np.all(design_carry[:5, s1_flag_col] == 0.0)


@pytest.mark.parametrize("bad_cols", [
    SENSORS + ["NO2(GT)"],
    ["CO(GT)"] + SENSORS[1:],
    list(reversed(SENSORS)),
    SENSORS + ["T"],
])
def test_design_blocks_reference_analyzers_and_wrong_schema(bad_cols):
    x, y = _synthetic_series(220, seed=4)
    model = Estimator("carry", SETTINGS).fit(x.iloc[:180], y.iloc[:180])
    bad_df = pd.DataFrame(1.0, index=x.index[180:], columns=bad_cols)
    with pytest.raises(ValueError, match="five ordered sensor"):
        model.predict(bad_df)
