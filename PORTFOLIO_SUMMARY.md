# QualityAwareML — Portfolio Summary

## Project Description

**QualityAwareML** is a reproducible, configuration-driven machine learning benchmark studying how **missing sensor measurements** and **sensor drift** degrade urban air-quality estimation on the UCI Air Quality dataset (9,357 hourly records, 2004–2005). Using strictly chronological train/validation/test splits and train-only preprocessing, it compares a median-imputed baseline against causal carry-forward + missingness flags and corruption-augmented Ridge regression across real hardware outages and a paired 4-scenario × 3-severity × 10-seed stress suite, plus an exploratory causal outage-aware reliability flag (`>3h` all-channel outage) analyzing the accuracy–coverage tradeoff and missed high-CO events.

---

## Technology Stack

- **Language & Environment**: Python 3.12 (`uv` lockfile, `hatchling` package build, `Makefile` one-command reproduction)
- **Data & Modeling**: `numpy 2.5.5`, `pandas 2.3.3`, `scikit-learn 1.8.0`, `threadpoolctl 3.8.0` (single-threaded determinism)
- **Visualization & Inspection**: `matplotlib 3.11.2` (4 publication figures), self-contained offline HTML5/CSS/JS + inline SVG dashboard (`artifacts/dashboard.html`)
- **Quality Assurance**: `pytest 9.2.0` (27 unit, leakage, causality, reliability, and determinism integration tests; 0 warnings), `ruff 0.17.8` (0 lint errors), SHA-256 raw archive & CSV verification

---

## Verified Metrics (Measured from Saved `artifacts/`)

All metrics are reproduced via `make check` on the chronological test split (`Jan 1 – Apr 4, 2005`, `n = 2,148` labeled hours; `263` high-CO hours `≥ 3.8 mg/m³`; 10 paired corruption seeds):

| Benchmark Dimension | Measured Output | Source Artifact |
|---|---|---|
| **Dataset Validation** | 9,357 consecutive hours audited (114 trailing blank rows stripped; `-200 → NaN`; `-1.9°C` preserved; SHA-256 verified) | `artifacts/audit.json` |
| **Observed Test MAE / RMSE** | Median `0.681 / 0.860` · Carry `0.678 / 0.858` · **Augmented `0.637 / 0.852`** (`-0.044` MAE vs. baseline) | `artifacts/summary.csv` |
| **Observed Validation Tradeoff** | Median `0.788` · **Carry `0.773`** · Augmented `0.833` (`+0.045` clean-data cost for drift hedging) | `artifacts/summary.csv` |
| **High-Severity Random Dropout (50%)** | Median `0.813 ± 0.007` · Carry `0.766 ± 0.009` · **Augmented `0.698 ± 0.004`** (`-0.115`, 10/10 seeds) | `artifacts/summary.csv` |
| **High-Severity Gradual Drift (±1.5 IQR)** | Median `1.391 ± 0.677` · Carry `1.391 ± 0.675` · **Augmented `0.969 ± 0.439`** (`-0.422`, 9/10 seeds) | `artifacts/summary.csv` |
| **High-Severity Mixed (50% Drop + Drift)** | Median `1.190 ± 0.260` · Carry `1.416 ± 0.574` (**degrades `+0.225`**) · **Augmented `0.999 ± 0.382`** (`-0.191`, 7/10 seeds) | `artifacts/summary.csv` |
| **Exploratory `>3h` Outage Flag (Observed Test)** | **94.1% coverage** (126 flagged hrs); Augmented RMSE `0.852 → 0.762` (`-0.091`); catches **15/15** top-5 worst errors; misses **27/263 (10.3%)** high-CO events | `artifacts/reliability.csv`, `artifacts/worst.csv` |
| **Exploratory `>3h` Outage Flag (72h/wk Outage)** | **55.9% ± 1.0% coverage**; Augmented MAE `0.800 → 0.621` (`-0.180`), RMSE `1.109 → 0.787` (`-0.322`); misses **124.7/263 (47.4%)** high-CO events | `artifacts/reliability.csv` |
| **Runtime & Test Verification** | Fit `2.5–21.2 ms`; full pipeline `~1.5 s` (1 thread); **27/27 pytest passed (0 warnings)**; exact bit-for-bit metric reproducibility | `artifacts/run.json` |

---

## Concise CV Bullets

- **QualityAwareML — Sensor Reliability & Drift Benchmark (Python, scikit-learn, pytest)**: Built a reproducible, leakage-tested ML pipeline on 9,357 hourly UCI Air Quality records comparing median imputation, causal carry-forward with missingness flags, and corruption-augmented Ridge across real outages and 10-seed paired corruption suites, showing corruption augmentation cuts high-drift MAE by `0.422 mg/m³` (`1.391 → 0.969`) while exposing carry-forward failure (`+0.225` MAE) under combined dropout and drift.
- **Selective Prediction & Reproducible Verification**: Implemented a causal `>3h` all-channel outage reliability flag, automated 27-test leakage/causality/determinism suite (`0` warnings), and an offline interactive HTML/SVG dashboard quantifying accuracy–coverage tradeoffs (observed test RMSE `0.852 → 0.762` at `94.1%` coverage, removing 15/15 worst errors while tracking `10.3%` missed high-CO events).

---

## Authorship & AI-Assistance Transparency

In keeping with academic and scholarship application integrity, this project clearly distinguishes between **my direction/verification** and **AI-assisted implementation**:

### My Own Work & Ownership
- **Problem formulation & research requirements**: Defined the research question (sensor missingness and drift reliability on UCI Air Quality), leakage-prevention requirements (chronological splits, train-only preprocessing, no reference-analyzer inputs), honesty standards (no invented metrics or overstated claims), and the exploratory outage-aware reliability flag specification (`>3h` all-channel threshold fixed without test retuning).
- **Review, critique, and independent mastery**: Reviewing the codebase, audit outputs, failure modes, and limitations in `docs/REPORT.md`, reproducing all experiments locally (`make check`), inspecting the interactive dashboard, and completing the exercises and conceptual review in `LEARNING_GUIDE.md` so I can explain and modify every component independently.

### AI-Assisted Implementation
- **Code & test authoring**: An AI coding assistant was used interactively to help scaffold and refine the Python package modules (`src/qualityawareml/`), `pytest` suite (`tests/`), matplotlib plotting scripts (`plots.py`), offline HTML/CSS/SVG dashboard (`dashboard.html`), and documentation drafts, while all experiments, tests, and benchmarks were executed locally and verified against actual saved output artifacts.
