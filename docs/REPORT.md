# QualityAwareML: Sensor Missingness and Drift in Air-Quality Estimation

## 1. Research Question & Problem Formulation

Low-cost metal-oxide chemical sensor arrays can estimate urban air pollutants continuously, but field deployments suffer from two chronic data-quality failures: **missing sensor readings** (intermittent dropouts or multi-day hardware outages) and **sensor/concept drift** (baseline shifts and seasonal response changes relative to a reference analyzer).

This study evaluates same-hour estimation of certified reference carbon monoxide concentration **`CO(GT)` (mg/m³)** from the five metal-oxide sensor channels (`PT08.S1(CO)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`) plus cyclical hour-of-day features (`sin(2πh/24)`, `cos(2πh/24)`). All other reference-analyzer outputs (`NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`) are strictly excluded from model inputs because they would not be available when deploying a low-cost sensor array without a reference station.

We ask two concrete questions:
1. How severely do real outages and controlled missingness/drift degrade a standard median-imputed linear model?
2. When do quality-aware preprocessing and training strategies (**causal carry-forward + missingness flags** and **corruption-augmented training**) improve reliability—and when do they fail?

---

## 2. Dataset Provenance, Validation & Chronological Splits

All data come from the original UCI Air Quality archive (`air+quality.zip`, SHA-256 `d4a64013...ab2b8a2a`; inner `AirQualityUCI.csv`, SHA-256 `13277ae5...e62f996`), audited automatically in `artifacts/audit.json`:

- **Actual vs. documented coverage**: `AirQualityUCI.csv` contains **9,357** strictly consecutive hourly timestamps from `2004-03-10 18:00:00` to `2005-04-04 14:00:00`, plus **114** trailing blank spreadsheet rows and 2 empty trailing columns. (The UCI catalog description states "9,358 instances" and "March 2004 to February 2005"; our parser validates the exact 9,357 rows and rejects unexpected gaps or malformed cells.)
- **Decimal & sentinel translation**: European decimal commas (`,`) are converted to floats and the sentinel value `-200` is translated to `NaN` across all numeric columns. Genuine negative temperatures down to `-1.9 °C` are preserved, while non-temperature negative values and `RH > 100%` are rejected.
- **Native missingness structure**:
  - `CO(GT)` target is missing on **1,683** hours (18.0%), mostly in multi-day reference-analyzer gaps during training.
  - All five `PT08` chemical sensors (and meteorological channels `T`, `RH`, `AH`) are missing simultaneously on the exact same **366** hours (3.9%)—representing full sensor-array outages rather than single-channel drops.
  - `NMHC(GT)` is missing on 8,443 hours (90.2%) and is excluded alongside all other reference-analyzer columns.

### Chronological Split Design (Zero Leakage)

| Split | Date Range | Total Hours | Labeled `CO(GT)` Hours | Sensor-Gap Hours | Labeled Sensor-Gap Hours |
|---|---|---:|---:|---:|---:|
| **Train** | `2004-03-10 18:00` → `2004-10-31 23:00` | 5,646 | 4,207 | 148 | 115 |
| **Validation** | `2004-11-01 00:00` → `2004-12-31 23:00` | 1,464 | 1,319 | 80 | 79 |
| **Test** | `2005-01-01 00:00` → `2005-04-04 14:00` | 2,247 | 2,148 | 138 | 136 |

Unlabeled hours (`CO(GT) == NaN`) remain in the chronological sensor timeline so carry-forward durations reflect true elapsed clock hours, and are excluded strictly at regression fitting and evaluation time. All scaling statistics (training medians and IQRs, stored in `artifacts/run.json`) and the high-CO threshold (`P90 = 3.8 mg/m³`) are fit on `train` only.

---

## 3. Methods Compared

All three strategies share the same Ridge regression backbone (`alpha = 10.0` per original training observation) and robust training-only scaling `(x - train_median) / train_IQR`:

1. **`median` (Simple Baseline)**: Replaces any missing sensor reading immediately with its training median (`0` after scaling); uses the 5 scaled sensor channels + `sin`/`cos` hour of day (7 features).
2. **`carry` (Quality-Aware Preprocessing)**: Applies strictly causal forward-fill up to `carry_hours = 3` hours per channel before falling back to the training median, and appends 5 binary pre-imputation missingness indicators (`x.isna()`) (12 features).
3. **`augmented` (Quality-Aware Preprocessing + Training)**: Uses the same `carry` preprocessing and 12 features, but fits Ridge on the original training split plus `12` deterministic synthetic replicas (`augmentation_seed = 8056`) where each week receives an independent per-sensor uniform offset in `[-0.50, +0.50]` train IQR and `20%` independent cell dropout. Regularization is scaled by `13×` (`alpha * len(matrices)`) to preserve effective regularization per original observation.

### Controlled Stress Protocol (Test Split)

On top of the **observed** (real) test split, we evaluate four paired corruption scenarios across 3 severity levels (`low`, `medium`, `high`) and **10 paired seeds** (`[11, 23, 37, 41, 53, 67, 71, 83, 97, 109]`):
- **Random dropout**: independent cell masking at `10%`, `25%`, `50%`.
- **Shared outages**: one all-channel outage block per 168h week lasting `6h`, `24h`, `72h`.
- **Gradual drift**: linear per-sensor ramp from `0` to `±0.25`, `±0.75`, `±1.50` training IQR over the test period, with random sign per sensor per seed.
- **Mixed (Dropout + drift)**: applies the exact same dropout mask and drift ramp simultaneously via spawned independent `SeedSequence` streams.

---

## 4. Experimental Results

All numbers below come directly from `artifacts/summary.csv`, `artifacts/runs.csv`, `artifacts/monthly.csv`, `artifacts/worst.csv`, and `artifacts/run.json`.

### 4.1 Observed (Real) Validation and Test Performance

| Split & Slice | n | Median MAE / RMSE | Carry + flags MAE / RMSE | Augmented MAE / RMSE | Aug MAE Δ vs Median |
|---|---:|---:|---:|---:|---:|
| **Validation — All** | 1,319 | 0.788 / 1.147 | **0.773 / 1.102** | 0.833 / 1.166 | +0.045 |
| Validation — Intact | 1,240 | 0.687 / 0.906 | **0.683 / 0.904** | 0.751 / 0.994 | +0.064 |
| Validation — Native outages | 79 | 2.377 / 3.014 | 2.180 / 2.731 | **2.130 / 2.679** | -0.247 |
| **Test — All** | 2,148 | 0.681 / 0.860 | 0.678 / 0.858 | **0.637 / 0.852** | **-0.044** |
| Test — Intact | 2,012 | 0.645 / 0.759 | 0.639 / 0.754 | **0.601 / 0.758** | -0.044 |
| Test — Native outages | 136 | 1.221 / 1.772 | 1.246 / 1.789 | **1.180 / 1.728** | -0.041 |
| Test — High CO (≥ 3.8 mg/m³) | 263 | 1.258 / 1.586 | **1.254 / 1.583** | 1.287 / 1.608 | +0.030 |
| Test — Final third (Mar–Apr) | 728 | 0.582 / 0.683 | 0.576 / 0.677 | **0.500 / 0.648** | **-0.082** |

**Finding 1 — A clean-data vs. late-deployment tradeoff**: On the nearer validation period (Nov–Dec 2004), `carry` modestly improves over `median` (`0.773` vs `0.788`), while `augmented` is **worse** (`0.833`, `+0.045`). However, across the later test period (Jan–Apr 2005), `augmented` beats both alternatives in every single test month (`2005-01` through `2005-04`), with its largest gain in the final third of test (`0.500` vs `0.582`, `-0.082` MAE). At the same time, `augmented` slightly underperforms on high-CO peaks (`1.287` vs `1.254`), consistent with heavier shrinkage toward the mean.

### 4.2 Controlled Corruption Across Severities and Seeds (Test Split, n = 2,148)

| Scenario | Level | Missing % | Median MAE ± SD | Carry MAE ± SD | Augmented MAE ± SD | Carry Δ ± SD | Augmented Δ ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dropout** | Low (10%) | 15.3% | 0.704 ± 0.005 | 0.686 ± 0.006 | **0.645 ± 0.003** | -0.018 ± 0.006 | -0.060 ± 0.005 |
| **Dropout** | Med (25%) | 29.5% | 0.741 ± 0.006 | 0.710 ± 0.006 | **0.663 ± 0.003** | -0.031 ± 0.007 | -0.079 ± 0.006 |
| **Dropout** | High (50%) | 53.0% | 0.813 ± 0.007 | 0.766 ± 0.009 | **0.698 ± 0.004** | -0.047 ± 0.006 | -0.115 ± 0.007 |
| **Outage** | Low (6h/wk) | 9.6% | 0.690 ± 0.005 | 0.688 ± 0.005 | **0.648 ± 0.004** | -0.003 ± 0.003 | -0.043 ± 0.003 |
| **Outage** | Med (24h/wk) | 19.7% | 0.724 ± 0.009 | 0.722 ± 0.010 | **0.681 ± 0.010** | -0.002 ± 0.003 | -0.043 ± 0.006 |
| **Outage** | High (72h/wk) | 46.3% | 0.844 ± 0.017 | 0.843 ± 0.015 | **0.800 ± 0.015** | -0.001 ± 0.003 | -0.044 ± 0.007 |
| **Drift** | Low (±0.25 IQR) | 6.1% | 0.746 ± 0.153 | 0.742 ± 0.152 | **0.680 ± 0.060** | -0.004 ± 0.000 | -0.066 ± 0.109 |
| **Drift** | Med (±0.75 IQR) | 6.1% | 0.953 ± 0.408 | 0.950 ± 0.406 | **0.787 ± 0.206** | -0.002 ± 0.002 | -0.166 ± 0.271 |
| **Drift** | High (±1.50 IQR) | 6.1% | 1.391 ± 0.677 | 1.391 ± 0.675 | **0.969 ± 0.439** | -0.000 ± 0.003 | -0.422 ± 0.434 |
| **Mixed** | Low | 15.3% | 0.760 ± 0.132 | 0.750 ± 0.147 | **0.687 ± 0.059** | -0.010 ± 0.016 | -0.074 ± 0.093 |
| **Mixed** | Med | 29.5% | 0.948 ± 0.279 | 0.977 ± 0.386 | **0.809 ± 0.199** | +0.029 ± 0.109 | -0.140 ± 0.175 |
| **Mixed** | High | 53.0% | 1.190 ± 0.260 | 1.416 ± 0.574 | **0.999 ± 0.382** | **+0.225 ± 0.319** | -0.191 ± 0.251 |

RMSE follows the same ordering across all 12 conditions (e.g., at High severity: Dropout `1.122 / 1.026 / 0.960`; Outage `1.136 / 1.137 / 1.109`; Drift `1.610 / 1.610 / 1.171`; Mixed `1.514 / 1.697 / 1.250`).

![Same-hour CO estimation under sensor corruption](../artifacts/stress.png)

---

## 5. Failure Modes & Mechanistic Analysis

Inspecting the learned weights, per-seed outcomes, and worst-case hours reveals **four concrete failure modes**:

1. **Why `carry` degrades under combined Dropout + Drift (`+0.225 ± 0.319` MAE at Mixed/High, losing 7/10 seeds)**:
   - On clean training data, `median` and `carry` concentrate weight on a single collinear channel, `PT08.S2(NMHC)` (weight `1.46`, out of `2.41` total sensor L1 weight).
   - Under 50% dropout + drift, `median` replaces half of the drifted readings with the un-drifted training median (`0` after scaling), inadvertently dampening half of the drift bias.
   - `carry` forward-fills up to 3 hours of *already drifted* readings into missing slots, keeping the corrupted drift active across ~94% of hours instead of 50%. On `last_third` under `mixed/high`, `carry` MAE jumps to `1.942` vs `1.492` for `median` (`+0.450`).
   - **Lesson**: Temporal imputation assumes recent observations are trustworthy; when readings are biased by drift, carrying them forward propagates bias rather than signal.

2. **Why `augmented` resists drift and dropout—and when it still loses**:
   - Exposing Ridge to random weekly per-sensor offsets and 20% cell dropout cuts the `PT08.S2` weight from `1.46` down to `0.56` and spreads weight across four sensors (`S1=0.44, S2=0.56, S4=0.30, S5=0.35`, total L1 `1.65`) plus stronger diurnal clock reliance (`sin_h = -0.183` vs `-0.066`).
   - Independent per-sensor drifts partially cancel across the array (`drift/high` MAE drops from `1.391` to `0.969`, winning 9/10 seeds; `last_third` MAE drops from `1.952` to `1.070`).
   - However, drift direction creates huge seed-to-seed variance (`SD = 0.439`–`0.677`). On 1/10 `drift/high` seeds and 3/10 `mixed/high` seeds, random drift signs on `PT08.S2` partially cancel the dataset's pre-existing negative seasonal bias (`-0.55 mg/m³` on observed test), allowing `median` to edge out `augmented`.

3. **Multi-day all-channel outages break every sensor-based model equally**:
   - In `artifacts/worst.csv`, **all 30 worst observed errors** (top 5 per method on both validation and test) occur during 5/5-channel outages—specifically Dec 14–16, 2004 (validation, actual CO `7.3–9.3 mg/m³`) and Feb 10–11, 2005 (test, during the 76-hour outage, actual CO `6.5–8.4 mg/m³`).
   - Once an outage exceeds `carry_hours = 3`, all models revert to the diurnal clock + intercept (`~1.78–1.98 mg/m³`), producing `4.5–7.5 mg/m³` errors during rush-hour pollution peaks.
   - Likewise, under `outage/high` (72h/week), `carry` offers virtually zero gain over `median` (`-0.001 ± 0.003` MAE, winning 5/10 seeds) because 69 of every 72 outage hours exceed the 3-hour carry window.

4. **Missingness indicators are inert without partial-dropout training**:
   - Because all five real sensors fail simultaneously in training, `carry`'s five missingness flags are perfectly collinear and receive negligible weight (`0.0005` each). Only `augmented` sees independent per-channel dropouts during training and learns non-trivial indicator adjustments.

![Observed test failure slices and high-severity paired MAE deltas](../artifacts/failures.png)

![Daily missingness across the record and monthly observed MAE](../artifacts/history.png)

---

## 6. Outage-Aware Reliability Flag (Exploratory Test Analysis)

> **Methodological disclosure**: This selective-prediction analysis is **exploratory** on the existing chronological test split (`Jan 1 – Apr 4, 2005`), not a fresh independent holdout validation. No thresholds, model weights, or hyperparameters were retuned on test data: the flagging rule (**flag whenever all five `PT08` sensor channels have been unavailable for `> 3` consecutive hours**) is fixed a priori to match the pre-existing `carry_hours = 3` limit (`outage_flag_hours = 3` in `configs/study.toml`) and is strictly causal (computed from sensor availability up to hour `t` only, with no access to `CO(GT)` or future timestamps).

### 6.1 Selective Accuracy vs. Coverage Before and After Flagging

All numbers below come directly from `artifacts/reliability.csv`, `artifacts/reliability_runs.csv`, and `artifacts/worst.csv` (mean ± sample SD across 10 paired seeds for simulated stresses).

#### Observed Splits (Real Missingness)

| Split & Method | Coverage (Kept / Total) | Flagged Hrs | MAE Before → Selective (Δ) | RMSE Before → Selective (Δ) | Flagged-Only MAE / RMSE | Missed High-CO (`≥3.8`) |
|---|---:|---:|---:|---:|---:|---:|
| **Validation — Median** | 94.5% (1,246 / 1,319) | 73 | 0.788 → 0.709 (-0.079) | 1.147 → 0.980 (-0.167) | 2.135 / 2.719 | 35 / 320 (10.9%) |
| **Validation — Carry** | 94.5% (1,246 / 1,319) | 73 | 0.773 → 0.693 (-0.080) | 1.102 → 0.924 (-0.178) | 2.133 / 2.717 | 35 / 320 (10.9%) |
| **Validation — Augmented** | 94.5% (1,246 / 1,319) | 73 | 0.833 → 0.761 (-0.073) | 1.166 → 1.014 (-0.152) | 2.070 / 2.650 | 35 / 320 (10.9%) |
| **Test — Median** | 94.1% (2,022 / 2,148) | 126 | 0.681 → 0.645 (-0.036) | 0.860 → 0.760 (-0.100) | 1.260 / 1.823 | 27 / 263 (10.3%) |
| **Test — Carry** | 94.1% (2,022 / 2,148) | 126 | 0.678 → 0.642 (-0.036) | 0.858 → 0.758 (-0.100) | 1.259 / 1.822 | 27 / 263 (10.3%) |
| **Test — Augmented** | 94.1% (2,022 / 2,148) | 126 | 0.637 → 0.603 (-0.034) | 0.852 → 0.762 (-0.091) | 1.188 / 1.755 | 27 / 263 (10.3%) |

- On observed test data, abstaining on **5.9%** of hours (`126 / 2,148`) removes **100% (15 / 15)** of the top-5 worst errors across all three models (`artifacts/worst.csv`, all during the Feb 8–11 76-hour outage) and cuts RMSE by `0.091–0.100 mg/m³` (~11%). On validation, it catches **14 / 15** top-5 worst errors (the lone exception is `median`'s error at `2004-12-14 18:00`, which occurred within the first 3 hours of an outage before the `>3h` flag triggered).
- However, the abstained hours disproportionately overlap with pollution episodes: flagging 5.9% of observed test hours misses **10.3% (`27 / 263`)** of high-CO hours (`≥ 3.8 mg/m³`), and flagging 5.5% of validation hours misses **10.9% (`35 / 320`)** of high-CO hours. On the remaining kept high-CO test hours (`n = 236`), MAE drops from `1.258 → 1.020` (`median`), `1.254 → 1.016` (`carry`), and `1.287 → 1.067` (`augmented`).

#### Controlled Stress Suite (Test Split, 10 Paired Seeds)

| Scenario & Level | Coverage ± SD | Flagged Hrs | Method | MAE Before → Selective (Δ ± SD) | RMSE Before → Selective (Δ ± SD) | Missed High-CO (`n ± SD`, %) |
|---|---:|---:|---|---:|---:|---:|
| **Dropout — Low** | 94.1% ± 0.0% | 126.0 | Augmented | 0.645 → 0.611 (-0.034 ± 0.000) | 0.862 → 0.773 (-0.089 ± 0.001) | 27.0 ± 0.0 (10.3%) |
| **Dropout — High** | 94.1% ± 0.0% | 126.0 | Median | 0.813 → 0.785 (-0.028 ± 0.000) | 1.122 → 1.063 (-0.059 ± 0.002) | 27.0 ± 0.0 (10.3%) |
| **Dropout — High** | 94.1% ± 0.0% | 126.0 | Carry | 0.766 → 0.736 (-0.031 ± 0.001) | 1.026 → 0.955 (-0.071 ± 0.002) | 27.0 ± 0.0 (10.3%) |
| **Dropout — High** | 94.1% ± 0.0% | 126.0 | Augmented | 0.698 → 0.668 (-0.031 ± 0.000) | 0.960 → 0.887 (-0.073 ± 0.001) | 27.0 ± 0.0 (10.3%) |
| **Outage — Low (6h/wk)** | 92.5% ± 0.1% | 161.3 | Augmented | 0.648 → 0.609 (-0.039 ± 0.004) | 0.872 → 0.774 (-0.098 ± 0.008) | 29.8 ± 2.1 (11.3%) |
| **Outage — Med (24h/wk)** | 82.6% ± 0.6% | 373.9 | Augmented | 0.681 → 0.607 (-0.075 ± 0.011) | 0.932 → 0.770 (-0.161 ± 0.024) | 50.6 ± 9.0 (19.2%) |
| **Outage — High (72h/wk)** | 55.9% ± 1.0% | 947.5 | Median | 0.844 → 0.667 (-0.177 ± 0.013) | 1.136 → 0.789 (-0.347 ± 0.027) | 124.7 ± 8.4 (47.4%) |
| **Outage — High (72h/wk)** | 55.9% ± 1.0% | 947.5 | Carry | 0.843 → 0.665 (-0.179 ± 0.014) | 1.137 → 0.792 (-0.345 ± 0.029) | 124.7 ± 8.4 (47.4%) |
| **Outage — High (72h/wk)** | 55.9% ± 1.0% | 947.5 | Augmented | 0.800 → 0.621 (-0.180 ± 0.014) | 1.109 → 0.787 (-0.322 ± 0.028) | 124.7 ± 8.4 (47.4%) |
| **Drift — High** | 94.1% ± 0.0% | 126.0 | Median | 1.391 → 1.399 (**+0.008 ± 0.042**) | 1.610 → 1.582 (-0.029 ± 0.058) | 27.0 ± 0.0 (10.3%) |
| **Drift — High** | 94.1% ± 0.0% | 126.0 | Carry | 1.391 → 1.399 (**+0.008 ± 0.042**) | 1.610 → 1.581 (-0.028 ± 0.057) | 27.0 ± 0.0 (10.3%) |
| **Drift — High** | 94.1% ± 0.0% | 126.0 | Augmented | 0.969 → 0.956 (-0.014 ± 0.027) | 1.171 → 1.114 (-0.057 ± 0.043) | 27.0 ± 0.0 (10.3%) |
| **Mixed — High** | 94.1% ± 0.0% | 126.0 | Median | 1.190 → 1.186 (-0.004 ± 0.016) | 1.514 → 1.490 (-0.024 ± 0.021) | 27.0 ± 0.0 (10.3%) |
| **Mixed — High** | 94.1% ± 0.0% | 126.0 | Carry | 1.416 → 1.426 (**+0.010 ± 0.036**) | 1.697 → 1.682 (-0.016 ± 0.042) | 27.0 ± 0.0 (10.3%) |
| **Mixed — High** | 94.1% ± 0.0% | 126.0 | Augmented | 0.999 → 0.987 (-0.012 ± 0.024) | 1.250 → 1.205 (-0.045 ± 0.033) | 27.0 ± 0.0 (10.3%) |

### 6.2 Accuracy–Coverage Tradeoff & Key Lessons

1. **Strong protection against silent multi-hour outages—at an explicit event-monitoring cost**: Under `outage/high` (72h/wk), selective MAE drops by `0.177–0.180 mg/m³` and RMSE drops by `0.322–0.347 mg/m³`, nearly recovering clean-test accuracy (`0.621` MAE / `0.787` RMSE for `augmented`). The honest tradeoff is that coverage falls to **55.9%**, leaving **47.4% (`124.7 / 263`) of high-CO events unpredicted**. For air-quality alerting, abstention is preferable to emitting false-safe `~1.9 mg/m³` predictions during an `8.4 mg/m³` peak, *provided* operators treat flagged hours as an explicit monitoring blackout rather than clean air.
2. **Independent random dropout does not trigger the all-5-channel `>3h` flag**: Even at 50% cell dropout, coverage remains `94.1%` (`126.0` native outage hours) because `(0.5^5)^4 ≈ 10^-6` makes 4-hour simultaneous random drops across all 5 channels vanishingly rare. All selective gains in `dropout` come strictly from filtering the pre-existing native outages.
3. **An outage flag cannot detect silent sensor drift**: In `drift/high` and `mixed/high`, sensors keep reporting biased values, so only the 126 native outage hours are flagged. In fact, for `median` and `carry` under `drift/high` (and `carry` under `mixed/high`), removing the 126 outage hours slightly **increases** selective MAE (`+0.008` to `+0.010`) because the un-drifted median fallback during an outage (`MAE 1.26`) was actually *less wrong* than the severely drifted active readings (`MAE ~1.40–1.43`). Outage flagging and drift monitoring are therefore complementary, not interchangeable.

![Outage-aware reliability flag accuracy-coverage tradeoff and missed high-CO events](../artifacts/reliability.png)

---

## 7. Runtime & Reproducibility Profile

Measured single-threaded (`threadpool_limits(limits=1)`) on Linux x86_64, Python 3.12.14 (`artifacts/run.json`):
- **Model fit time**: `median` **~2.9–3.0 ms**, `carry` **~2.6–2.7 ms**, `augmented` **~20.3–21.2 ms** (~7× slower due to 13× expanded design matrix, still negligible in absolute terms).
- **Test-set prediction time (2,247 hours)**: `median` **~0.6–0.7 ms**, `carry` **~0.7–0.8 ms**, `augmented` **~0.7–0.8 ms**.
- **Full pipeline runtime** (366 evaluations, selective reliability analysis, 4 PNG figures, and interactive HTML dashboard): **~1.5 s** end-to-end.

---

## 8. Limitations

1. **Single-station, one-year scope**: Data come from a single roadside monitoring device in one Italian city (March 2004 – April 2005). Results do not automatically generalize to multi-site networks or different sensor chemistries.
2. **Exploratory status of the outage-flag evaluation**: Although the `>3h` threshold was chosen a priori from `carry_hours = 3` with zero test retuning, it was evaluated on the same historical test split after inspecting native outage failure modes; confirming operational coverage/alert tradeoffs requires a prospective deployment or independent multi-station holdout.
3. **Linear model family & omitted meteorological covariates**: We restricted inputs to the 5 chemical sensors + hour-of-day with linear Ridge regression to keep failure mechanisms transparent. Adding temperature (`T`), relative humidity (`RH`), absolute humidity (`AH`), day-of-week, or nonlinear models (e.g., gradient boosted trees with native missingness handling) could reduce observed baseline error—though `T`, `RH`, and `AH` go missing on the exact same 366 hours as the chemical sensors.
4. **Persistent negative bias on observed validation and test (`-0.46` to `-0.76 mg/m³`)**: Because the training window spans mostly spring–autumn (Mar–Oct 2004) while validation and test span winter–early spring (Nov 2004 – Apr 2005), real seasonal/concept shift causes systematic underprediction across all three models. Static offline augmentation cannot eliminate directional mean shift without online recalibration or periodic reference checks.
5. **Simplified corruption models & blind spot to drift**: Real field drift can be nonlinear, temperature/humidity-coupled, or multiplicative rather than a pure additive linear ramp, and the outage-only flag does not detect drift when sensors remain online.

---

## 9. Concrete Next Steps

1. **Pair outage flagging with online cross-sensor drift detection**: Flag predictions when cross-sensor residuals diverge beyond training bounds (catching silent single-sensor drift that the outage-only flag misses), and evaluate both flags jointly on a fresh multi-station or prospective holdout.
2. **Periodic sparse recalibration**: Evaluate how much a small budget of reference-analyzer checks (e.g., 1 day/month) reduces the `-0.55 mg/m³` winter seasonal bias.
3. **Include meteorological covariates & nonlinear baselines**: Compare `augmented` Ridge against `HistGradientBoostingRegressor` (with and without `T`, `RH`, `AH` and corruption augmentation) under the exact same paired stress suite.
4. **Multiplicative & humidity-coupled drift tests**: Extend `stress.py` to test gain drift (`(1 + α) * x`) and cross-sensitivity shift, plus out-of-distribution `carry_hours` sensitivity sweeps (`1h`, `3h`, `6h`, `12h`).
