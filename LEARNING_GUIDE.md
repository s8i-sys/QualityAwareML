# QualityAwareML Learning Guide & Interview Prep

This guide is designed to help you understand **every module, mathematical design choice, failure mode, and methodological safeguard** in `QualityAwareML`—so you can reproduce, extend, and confidently defend this project in a Data Engineering & AI (DEAI) Master's scholarship interview.

---

## 1. Architecture & Component Walkthrough

Read the codebase in pipeline execution order:

```mermaid
flowchart LR
    A["configs/study.toml"] --> B["data.py<br/>Validate & Split"]
    B --> C["models.py<br/>Fit & Causal Flag"]
    B --> D["stress.py<br/>Paired Corruptions"]
    C --> E["experiment.py<br/>Score & Slice"]
    D --> E
    E --> F["plots.py + dashboard.html<br/>Figures & Inspector"]
    F --> G["pipeline.py<br/>CLI & Manifests"]
```

| File | Responsibility | Key Functions / Classes | Why It Matters |
|---|---|---|---|
| `configs/study.toml` | Single source of truth for hashes, dates, model params, stress grids, seeds | `[source]`, `[split]`, `[model]`, `[experiment]`, `[levels.*]` | Eliminates magic constants; copied verbatim into `artifacts/study.toml` and hashed in `run.json`. |
| `src/qualityawareml/data.py` | Cryptographic verification, strict parsing, sentinel mapping, chronological splits | `verify()`, `load()`, `parse_csv()`, `split()` | Catches silent data corruption, strips 114 blank trailing rows, maps `-200 → NaN` without breaking `-1.9°C` temperatures, guarantees consecutive hourly timestamps. |
| `src/qualityawareml/models.py` | Leakage-safe preprocessing, 3 Ridge strategies, causal outage reliability flag | `Estimator`, `outage_streak()`, `reliability_flag()` | Enforces train-only medians/IQRs, strict 5-sensor schema (blocking reference analyzers), causal carry-forward (`limit=3`), and `>3h` outage flagging. |
| `src/qualityawareml/stress.py` | Controlled multi-seed test perturbations | `corrupt()` | Uses `SeedSequence(seed).spawn(3)` so `mixed` applies the exact same dropout mask as `dropout` and exact same drift ramp as `drift`. |
| `src/qualityawareml/experiment.py` | Training, paired test evaluation, failure slicing, selective prediction metrics | `run()`, `slices()`, `selective_metrics()`, `summarize()`, `summarize_reliability()` | Computes paired deltas vs. Median baseline, monthly drift, worst hours, and before-vs-after outage flagging including missed high-CO events. |
| `src/qualityawareml/plots.py` & `dashboard.html` | Offline matplotlib figures and self-contained HTML/SVG inspector | `plot_summary()`, `plot_history()`, `plot_failures()`, `plot_reliability()`, `dashboard()` | Produces 4 PNG charts and embeds all study results directly into a zero-dependency interactive HTML file. |
| `src/qualityawareml/pipeline.py` | Config validation, single-threaded execution, reproducible manifests | `validate()`, `reproduce()`, `main()` | Uses `threadpool_limits(limits=1)` so BLAS threading never introduces run-to-run variance; writes `audit.json` and `run.json`. |
| `tests/` | Automated guardrails (27 tests, 0 warnings) | `test_data.py`, `test_leakage_and_models.py`, `test_reliability.py`, `test_stress_and_pipeline.py`, `test_integration.py` | Proves zero test/future/schema leakage, verifies boundary conditions, and checks exact determinism across repeated runs. |

---

## 2. Core Concepts You Must Understand

### A. Four Types of Data Leakage Prevented Here
1. **Temporal / Autocorrelation Leakage**: Air-quality time series are strongly correlated hour-to-hour. Random K-fold CV leaks adjacent hours (`t-1`, `t+1`) into training while evaluating `t`. We use strict chronological splits (`train < 2004-11-01 <= validation < 2005-01-01 <= test`).
2. **Preprocessing Statistic Leakage**: Computing medians, IQRs, or `high_co` (`P90 = 3.8 mg/m³`) across the full dataset leaks future scale and distribution information. Here, all statistics are computed strictly inside `Estimator.fit(train)` and `run()` on `train`.
3. **Future-Within-Sequence Leakage**: Using bidirectional interpolation or `bfill()` during deployment would peek at future sensor readings. `Estimator.repair()` uses strictly causal `ffill(limit=3)`, and `outage_streak()` counts consecutive unavailable hours strictly forward from the past.
4. **Target / Reference-Analyzer Leakage**: The UCI dataset contains co-located reference analyzer columns (`NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`). Including them as features would cheat because a deployed low-cost sensor node does not carry a reference station. `Estimator.design()` and `outage_streak()` raise `ValueError` if columns are anything other than the exact 5 ordered `PT08` channels.
5. **Test-Set Retuning Leakage (Exploratory vs. Confirmatory)**: When we added the `>3h` outage reliability flag after inspecting test outage errors, we did **not** tune the threshold on test data—we fixed `outage_flag_hours = 3` a priori from `carry_hours = 3` and explicitly disclosed the test evaluation as **exploratory**, not an independent fresh validation.

### B. Why Unlabeled Hours Stay in the Timeline
`CO(GT)` is missing on 1,683 hours. If those rows were dropped before splitting or predicting, timestamps separated by days would become adjacent in `DataFrame.iloc`, causing `ffill(limit=3)` and `outage_streak()` to count rows instead of clock hours. Instead, unlabeled hours remain in the grid during repair/flagging and are masked out (`valid = y.notna()`) only when fitting Ridge and computing residuals.

### C. Paired Monte Carlo Evaluation & Variance Reduction
Evaluating `median`, `carry`, and `augmented` on the *exact same* corrupted test matrices per seed lets us compute **paired differences** (`mae_delta = mae_method - mae_median` per seed). Under `drift/high`, individual model MAE has huge seed-to-seed variance (`SD = 0.44–0.68`) because random drift signs can either worsen or partially cancel the existing `-0.55 mg/m³` seasonal bias; paired deltas isolate strategy differences cleanly.

### D. Regularization Invariance Under Data Augmentation
In `models.py` (`Estimator.fit`), `augmented` stacks the original training matrix plus `12` synthetic replicas (`13` copies total). The Ridge objective is:
$$\min_w \sum_{i=1}^{13 N} (y_i - x_i^\top w)^2 + \alpha_{\text{eff}} \|w\|_2^2$$
Multiplying the residual sum of squares by `13` without multiplying `alpha` by `13` would shrink effective L2 regularization by `13×`, confounding augmentation with under-regularization. Scaling `alpha = ridge_alpha * len(matrices)` keeps per-observation regularization identical across all three models.

### E. Why `carry` Failed Under `mixed/high` — and Why `augmented` Won
Inspecting the fitted Ridge coefficients on `train`:
- `median` / `carry`: `PT08.S2(NMHC)` gets weight **`1.46`** (total sensor L1 norm `2.41`), while `PT08.S4` and `PT08.S5` get only `~0.07`.
- `augmented`: `PT08.S2(NMHC)` drops to **`0.56`** (total sensor L1 norm `1.65`), spreading weight across `S1 (0.44)`, `S2 (0.56)`, `S4 (0.30)`, and `S5 (0.35)`.

Under `mixed/high` (50% dropout + ±1.50 IQR drift):
- `median` accidentally replaces 50% of drifted values with `0` (the un-drifted training median), damping half the drift.
- `carry` forward-fills drifted values into gaps, keeping the drift active across ~94% of hours on its oversized `PT08.S2` weight—raising MAE to `1.416` vs `1.190` for `median` (`+0.225 ± 0.319`).
- `augmented` hedges across four channels so independent per-sensor drifts partially cancel (`0.999` MAE), at the honest cost of slightly worse accuracy on clean validation hours (`0.833` vs `0.788`) and high-CO spikes (`1.287` vs `1.258`).

### F. Selective Prediction & the Accuracy–Coverage Tradeoff
When all 5 sensors are dead for `>3` consecutive hours, carry-forward expires and every model outputs a near-constant diurnal clock guess (`~1.8–2.0 mg/m³`). Flagging those hours:
- Cuts observed test RMSE by ~11% (`0.852 → 0.762` for `augmented`) and removes **15/15** worst observed test errors at `94.1%` coverage.
- Costs **10.3%** missed high-CO events on observed test (`27/263`) and **47.4%** (`124.7/263`) under severe 72h/wk outages (`55.9%` coverage).
- Cannot detect **silent drift** when sensors keep reporting values (`drift/high`, `mixed/high`).

---

## 3. Important Code Sections to Read First

Open and trace these five sections in order:
1. **`src/qualityawareml/data.py` (`parse_csv`, lines 48–79)**: Notice how trailing empty columns/rows are validated strictly, how `np.diff(frame.index.as_unit("s").asi8) == 3600` enforces exact hourly spacing, and why `frame.drop(columns="T") < 0` permits negative temperatures (`-1.9°C`) while rejecting impossible negative concentrations.
2. **`src/qualityawareml/models.py` (`outage_streak`, `reliability_flag`, `Estimator`, lines 11–81)**: Notice the exact alignment between `ffill(limit=3)` and `outage_streak(x) > 3`, and how `_replicas()` applies weekly block offsets + independent dropout strictly inside `fit()`.
3. **`src/qualityawareml/stress.py` (`corrupt`, lines 7–23)**: Notice `SeedSequence(seed).spawn(3)` and why `mixed` reuses the exact same `drop` and `drift` streams.
4. **`src/qualityawareml/experiment.py` (`selective_metrics` & `summarize`, lines 42–188)**: Trace how `high_co_missed` is computed from the training P90 threshold and how `summarize()` joins against `median` on `(split, scenario, level, seed, subset)` for paired deltas.
5. **`tests/test_leakage_and_models.py` & `tests/test_reliability.py`**: Read these tests as executable specifications of every scientific invariant.

---

## 4. Practical Self-Study Exercises

Complete the six core exercises in [`docs/EXERCISES.md`](docs/EXERCISES.md) plus this seventh reliability-flag exercise:

- **Exercise 1**: Audit `artifacts/audit.json` (9,357 vs 9,358 rows, `-200` vs `-1.9°C`, identical 366 sensor gaps).
- **Exercise 2**: Intentionally break causality (`bfill(limit=1)`) and schema guards in `models.py` and watch `pytest` catch both bugs.
- **Exercise 3**: Use `artifacts/dashboard.html` to scrub the Jan 2–5 52-hour real outage and inspect why `carry` blows up on `mixed/high`.
- **Exercise 4**: Create a copy of `configs/study.toml` with `carry_hours = 12` and compare outputs without touching code.
- **Exercise 5**: Inspect learned Ridge coefficients and verify the `PT08.S2` concentration vs. diversification mechanism.
- **Exercise 6**: Implement one extension (e.g., `HistGradientBoostingRegressor` or multiplicative gain drift).
- **Exercise 7 (Outage Reliability Flag)**: In `artifacts/dashboard.html`, toggle **Outage Flag (>3h)** between `Full (100%)` and `Selective` across `Observed`, `Outage (high)`, and `Drift (high)`. Watch the Severity Curve overlay dashed vs. solid lines and explain why `Selective` dramatically lowers `Outage (high)` error while slightly *raising* `Carry` MAE on `Mixed (high)`.

---

## 5. Likely Scholarship Interview Questions & Model Answers

### Q1. Why did you choose a linear Ridge model instead of a deep neural network or gradient-boosted tree?
> **Model answer**: Our research question is mechanistic—understanding *how* missingness, imputation, and drift interact to cause failure modes. With linear Ridge on robust-scaled sensors, we can directly inspect learned channel weights and prove *why* carry-forward failed under combined dropout + drift (`PT08.S2` weight `1.46` propagating drifted readings) and *why* corruption-augmented training helped (diversifying weight across four sensors, cutting `PT08.S2` to `0.56`). A nonlinear model like `HistGradientBoostingRegressor` is a clear next step documented in `REPORT.md`, but starting with an interpretable, fast (`~20 ms` fit), strictly leakage-tested baseline gave us crisp diagnostic insight without overfitting a single-station 9,357-hour dataset.

### Q2. How do you know your pipeline has zero data leakage?
> **Model answer**: We guard against four distinct leakage paths and verify each with automated tests in `tests/test_leakage_and_models.py`, `tests/test_reliability.py`, and `tests/test_integration.py`: (1) strict chronological splits so future months never enter training; (2) all scaling medians, IQRs, augmentation offsets, and the `P90` high-CO threshold are fit on `train` only—verified in integration tests against `run.json`; (3) carry-forward and the `>3h` outage flag are strictly causal, tested by mutating future timestamps `t+1..` and asserting predictions and flags at `<= t` are bit-for-bit identical; and (4) an explicit schema guard rejects any reference-analyzer or non-sensor columns.

### Q3. Why did `augmented` perform *worse* than `median` on validation (Nov–Dec 2004) yet *better* on test (Jan–Apr 2005)?
> **Model answer**: Corruption-augmented training acts as structured regularization that shrinks and diversifies sensor weights to hedge against offset drift and channel loss. On Nov–Dec 2004—immediately after the Mar–Oct training window—sensors are still relatively close to training calibration, so hedging costs sharpness (`0.833` vs `0.788` MAE). By Jan–Apr 2005, real seasonal and sensor drift accumulates, and the diversified weights outperform in all four test months, with the largest gain (`-0.082` MAE) in the final third (Mar–Apr 2005). That clean-vs-shifted tradeoff is a real finding, not noise.

### Q4. Why did `carry` beat `median` on random dropout, yet lose badly (`+0.225` MAE) on combined dropout + drift?
> **Model answer**: Carry-forward assumes recent observations are trustworthy. Under pure random dropout, holding a recent reading for up to 3 hours preserves true local CO dynamics. Under severe drift + 50% dropout, however, `median` replaces half the drifted readings with the un-drifted training median (`0` after scaling), accidentally damping half the drift error. `carry` instead copies already-drifted values into the gaps, keeping the drift active across ~94% of hours on its oversized `PT08.S2` weight (`1.46`).

### Q5. Why were `carry`'s five missingness indicator features almost useless (`weight ≈ 0.0005`)?
> **Model answer**: In the real UCI dataset, all five `PT08` sensors fail simultaneously on the exact same 366 hours (hardware/power outages). Because `carry` never sees single-channel dropouts during training, its five binary missingness indicators are perfectly collinear and carry no per-channel reweighting signal. Only `augmented`, which injects 20% independent cell dropout during training, actually teaches the model how to adjust when individual channels drop out.

### Q6. Why do you classify the `>3h` outage reliability flag evaluation as "exploratory"?
> **Model answer**: Because we designed and evaluated it *after* inspecting the observed test failure modes (`worst.csv` showed all 15 worst test errors happened during multi-day 5/5-channel outages). Even though we did not retune any threshold or model weight on test data—fixing `outage_flag_hours = 3` a priori to match `carry_hours = 3`—reusing the same test split cannot serve as a fresh confirmatory validation. Confirming operational coverage/alert tradeoffs requires a prospective deployment or independent station holdout.

### Q7. Your outage flag cuts observed test RMSE by ~11%, so why not always abstain during outages?
> **Model answer**: Because abstention creates an accuracy–coverage tradeoff with real operational consequences. On observed test data, flagging `5.9%` of hours misses `10.3%` (`27/263`) of high-CO episodes (`≥3.8 mg/m³`); under 72h/wk outages, coverage drops to `55.9%` and `47.4%` of high-CO events go unpredicted. Abstaining is safer than silently outputting a false-safe `~1.9 mg/m³` prediction during an `8.4 mg/m³` spike *only if* downstream operators treat flagged hours as an explicit monitoring blackout rather than clean air. Moreover, an outage flag is completely blind to silent sensor drift when sensors remain online.

### Q8. How did you ensure reproducibility beyond just setting a random seed?
> **Model answer**: We locked exact Python 3.12 and dependency versions in `uv.lock`, pinned cryptographic SHA-256 checksums for both the UCI ZIP and inner CSV in `configs/study.toml`, enforced `threadpool_limits(limits=1)` to prevent BLAS threading nondeterminism, used explicit `np.random.SeedSequence(seed).spawn(3)` streams, wrote full environment/config manifests (`audit.json`, `run.json`), and added an integration test (`tests/test_integration.py`) that runs the pipeline twice and asserts exact metric equality across all output CSVs.

### Q9. What is the biggest limitation of the dataset and your current solution, and what would you build next?
> **Model answer**: First, all models suffer a persistent negative bias (`-0.46` to `-0.76 mg/m³`) in winter because training spans spring–autumn (Mar–Oct 2004) while evaluation spans winter–early spring (Nov 2004 – Apr 2005); static offline augmentation cannot remove directional seasonal shift without periodic sparse recalibration. Second, the outage flag cannot catch silent drift while channels report values. Next, I would add an online label-free cross-sensor residual monitor to flag single-sensor drift, test sparse monthly recalibration budgets, and benchmark nonlinear models with meteorological covariates (`T`, `RH`, `AH`) on a multi-station dataset.

### Q10. How much of this project was AI-assisted, and what is genuinely your own work?
> **Model answer**: Be completely transparent—match [`PORTFOLIO_SUMMARY.md`](PORTFOLIO_SUMMARY.md). Explain clearly that you directed the research problem, constraints (no leakage, strict reproducibility, honest reporting, exploratory outage-flag extension without test retuning), reviewed the methodology and experimental findings, verified all runs locally via `make check`, and mastered the mechanisms through the code and exercises—while using an AI coding assistant to accelerate software engineering boilerplate, test scaffolding, plotting code, and dashboard HTML/SVG implementation. Admissions committees strongly respect transparent attribution paired with deep, demonstrable conceptual mastery.
