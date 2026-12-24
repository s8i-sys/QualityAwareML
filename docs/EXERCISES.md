# QualityAwareML Workflow Guide & Hands-On Exercises

This guide explains **why** each step in `QualityAwareML` is designed the way it is, and gives you six self-contained exercises so you can verify every decision, modify experiments, and explain the project independently.

---

## Part 1: The Reproducible Workflow (Mental Model)

Follow the data from raw ZIP to dashboard in five strictly separated stages:

```text
configs/study.toml
       │
       ▼
1. data.py       Verify SHA-256 of ZIP & CSV → parse EU decimals → map -200 to NaN
                 → assert consecutive hourly timestamps → chronological train/val/test split
       │
       ▼
2. models.py     Fit ONLY on train (median, IQR, Ridge weights; synthetic replicas on train only)
                 → enforce strict 5-sensor input schema (blocks reference-analyzer leakage)
       │
       ▼
3. stress.py     Generate deterministic, paired test corruptions (dropout, outage, drift, mixed)
                 using SeedSequence.spawn(3) so mixed reuses exact single-stress draws
       │
       ▼
4. experiment.py Score observed val/test + 4×3×10 paired test runs across 7 diagnostic slices
                 → compute paired deltas vs Median baseline + monthly drift + worst hours
       │
       ▼
5. plots.py &    Save audit.json, run.json, CSVs, 3 PNG figures, and self-contained dashboard.html
   pipeline.py
```

### Five Decisions You Should Be Ready to Defend

1. **Why keep unlabeled hours (`CO(GT) == NaN`) in the DataFrame until `fit()` / `scores()`?**
   If you dropped missing-label rows early, two timestamps separated by 24 hours would look adjacent (`iloc[t-1]` and `iloc[t]`), making `ffill(limit=3)` silently carry values across multi-day gaps. Keeping the hourly grid intact guarantees `carry_hours = 3` always means 3 clock hours.
2. **Why chronological splits instead of random K-fold CV?**
   Hourly air-quality readings are strongly autocorrelated. Random splitting lets the model see hour `t-1` and `t+1` in training while predicting hour `t`, inflating accuracy and hiding real multi-month sensor drift.
3. **Why exclude `NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, and `NO2(GT)`?**
   They come from the expensive co-located reference station—the exact equipment a low-cost sensor array is trying to replace. Using them as inputs would be target/deployment leakage.
4. **Why paired seeds with `SeedSequence.spawn(3)`?**
   Comparing `median`, `carry`, and `augmented` on the *exact same* corrupted test matrices isolates strategy differences from random draw noise. Spawning 3 independent streams ensures `mixed` applies the exact same dropout mask as `dropout` and the exact same drift ramp as `drift` for a given seed.
5. **Why scale Ridge `alpha` by `len(matrices)` in `augmented`?**
   Adding 12 synthetic copies increases the training sum-of-squared-errors term by `13×`. Without multiplying `alpha` by `13`, effective L2 regularization would shrink by `13×`, confounding augmentation with weaker regularization.

---

## Part 2: Hands-On Exercises

### Exercise 1 — Audit the Raw Data Yourself
**Goal**: Independently verify the dataset's quirks (row count, padding rows, `-200` sentinel vs. negative temperature, and simultaneous outages).

1. Run the pipeline and open `artifacts/audit.json`:
   ```bash
   uv run --locked qualityawareml --config configs/study.toml
   cat artifacts/audit.json
   ```
2. Answer these questions from `audit.json`:
   - How many hourly records exist vs. how many trailing padding rows were stripped?
   - Why is `min_after_translation["T"] = -1.9` valid while `-200` was mapped to `NaN`?
   - Notice `sentinel_counts` for all five `PT08.*` channels: why are they all identically `366`?
3. **Check your understanding**: Explain why `NMHC(GT)` (8,443 missing out of 9,357) would be a terrible primary prediction target even if you only wanted to predict a single pollutant.

---

### Exercise 2 — Break a Leakage Guard on Purpose (Then Fix It)
**Goal**: See how the test suite catches subtle leakage bugs before they contaminate results.

1. Run the existing test suite to confirm all 21 tests pass:
   ```bash
   uv run --locked pytest -v
   ```
2. Temporarily introduce one of these classic leakage bugs (revert afterwards with `git checkout -- src/`):
   - **Bug A (Future leakage in repair)**: In `src/qualityawareml/models.py`, change `x.ffill(limit=...)` to `x.ffill(limit=...).bfill(limit=1)` (peeking 1 hour into the future). Run `uv run --locked pytest tests/test_leakage_and_models.py` and observe `test_carry_and_design_are_strictly_causal_no_future_leakage` fail.
   - **Bug B (Schema/reference-analyzer leakage)**: Remove the `if list(x.columns) != SENSORS:` check in `models.py` and run `pytest`. Observe `test_design_blocks_reference_analyzers_and_wrong_schema` fail.
3. Revert your edit (`git checkout -- src/qualityawareml/models.py`) and confirm `pytest` is green again.

---

### Exercise 3 — Inspect the Real 52-Hour Outage and Mixed-Stress Failure in the Dashboard
**Goal**: Connect aggregate numbers to concrete hour-by-hour sensor behavior.

1. Open `artifacts/dashboard.html` in your browser.
2. Select **Stress Scenario = Observed (Real test data)** and look at **First test week (Jan 1–8)** in the Hourly Trace Inspector:
   - Scrub across **Jan 2 21:00 → Jan 5 00:00** (the red-shaded 52-hour all-channel outage).
   - Watch the orange `Carry + flags` sensor line hold the last S1 reading for exactly 3 hours, then drop onto the grey dashed training median (`1058`).
   - Switch to the **Worst Observed Test Hours** tab at the bottom. Confirm that every single top-5 failure across all 3 models occurs when `Missing ch = 5 / 5`.
3. Now switch **Stress Scenario = Dropout + drift**, **Severity = High**, **Slice = All labeled hours**:
   - Observe the `Carry + missing flags` KPI badge turn red (`Δ +0.225 ± 0.319`).
   - Look at the **Per-seed MAE across 10 seeds** chart: identify which seeds (`s41`, `s71`, etc.) cause the biggest blow-up for `carry`, and notice which seeds (`s67`) behave differently.
   - Explain in your own words why `median` accidentally beats `carry` under `mixed/high`!

---

### Exercise 4 — Run a Controlled Config Experiment (`carry_hours` Sensitivity)
**Goal**: Practice configuration-driven experimentation without touching Python code.

1. Copy `configs/study.toml` to a scratch config:
   ```bash
   cp configs/study.toml configs/carry12.toml
   ```
2. Edit `configs/carry12.toml`:
   - Change `carry_hours = 3` to `carry_hours = 12`
   - Change `output = "artifacts"` to `output = "artifacts_carry12"`
3. Run the pipeline on your new config:
   ```bash
   uv run --locked qualityawareml --config configs/carry12.toml
   ```
4. Compare `artifacts/summary.csv` vs. `artifacts_carry12/summary.csv` on `observed`, `outage/high`, and `mixed/high`:
   - Does a longer 12-hour carry window help during `outage/medium` (24h outages), or does carrying stale night-time readings into morning rush hour hurt?
   - Clean up `configs/carry12.toml` and `artifacts_carry12/` when finished if you want a clean workspace.

---

### Exercise 5 — Diagnose the Mechanism via Learned Coefficients
**Goal**: Verify mathematically why `augmented` resists drift.

Run this quick one-liner to inspect the fitted Ridge coefficients of all three models:

```bash
uv run --locked python -c '
import tomllib, numpy as np
from qualityawareml.data import load, split, SENSORS, TARGET
from qualityawareml.models import Estimator, MODELS
cfg = tomllib.load(open("configs/study.toml", "rb"))
parts = split(load(cfg["source"])[0], **cfg["split"])
for m in MODELS:
    e = Estimator(m, cfg["model"]).fit(parts["train"][SENSORS], parts["train"][TARGET])
    print(f"{m:10s}", np.round(e.regressor.coef_[:5], 3), "L1=", round(np.abs(e.regressor.coef_[:5]).sum(), 3))
'
```

- Compare `PT08.S2(NMHC)` (index 1) across `median`, `carry`, and `augmented`.
- Why does concentrating `1.46` weight on one channel make a linear estimator brittle to random per-channel drift, even when it has low error on clean training/validation data?

---

### Exercise 6 — Extension Challenge: Add a 4th Strategy or Weather Covariates
**Goal**: Extend the modular codebase cleanly with tests.

Pick one extension to implement on a new branch:
1. **Option A (Online Drift / Outage Abstention)**: Add a function that flags hours where `all_channels_missing` exceeds `carry_hours`, and compute selective MAE/coverage when abstaining on flagged hours vs. predicting on all hours.
2. **Option B (Nonlinear Quality-Aware Model)**: Add `HistGradientBoostingRegressor` (which handles `NaN` natively without imputation) to `models.py` as a 4th method, add it to the leakage tests, re-run `study.toml`, and compare its `fit_ms`, `predict_ms`, observed error, and `drift/high` resilience against `augmented` Ridge.
3. **Option C (Gain / Multiplicative Drift)**: Add a `"gain_drift"` scenario in `stress.py` (`changed *= (1 + ramp * signs)`) and test whether `augmented` still outperforms when sensor sensitivity scales multiplicatively instead of shifting additively.
