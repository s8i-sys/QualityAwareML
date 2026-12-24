# QualityAwareML

**Reproducible sensor-reliability benchmark investigating how missing measurements and sensor drift degrade air-quality estimation on the UCI Air Quality dataset.**

QualityAwareML estimates same-hour certified carbon monoxide concentration **`CO(GT)` (mg/m³)** from five co-located metal-oxide chemical sensor channels (`PT08.S1`–`PT08.S5`) plus cyclical hour-of-day features (`sin`/`cos`). All reference-analyzer columns are strictly excluded from inputs, all preprocessing statistics are fit on the chronological training split only, and both real hardware outages and paired multi-seed corruptions are evaluated—alongside an exploratory outage-aware reliability flag (`>3h` all-channel unavailability).

---

## Quickstart & One-Command Reproduction

**Prerequisites**: Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install exact locked dependencies
uv sync --locked

# 2. Run linter, full 27-test suite (0 warnings), and complete real-data benchmark
make check

# Or run individual commands directly:
uv run --locked ruff check src tests
uv run --locked pytest -q
uv run --locked qualityawareml --config configs/study.toml
```

Open the locally generated `artifacts/dashboard.html` directly in any browser (100% offline, zero external network calls) to explore metrics, per-seed uncertainty, hourly cleaning traces, and the live `Outage Flag (>3h)` selective-prediction toggle. *(To respect UCI's non-redistribution terms, neither `data/raw/air+quality.zip` nor the data-embedded `artifacts/dashboard.html` is committed to Git; `make reproduce` fetches the verified archive directly from UCI and builds `artifacts/dashboard.html` locally in ~1.5 s.)*

![Interactive offline dashboard preview](docs/dashboard_preview.png)

---

## Architecture & Pipeline Flow

```mermaid
flowchart TD
    CFG["configs/study.toml<br/>(Hashes, Splits, Model & Stress Params)"] --> DATA["data.py<br/>SHA-256 Audit · EU Decimal Parse<br/>-200 → NaN · Consecutive Hourly Check"]
    DATA --> SPLIT["Chronological Split<br/>Train: Mar–Oct 2004 (4,207 labeled)<br/>Val: Nov–Dec 2004 (1,319 labeled)<br/>Test: Jan–Apr 2005 (2,148 labeled)"]
    SPLIT --> FIT["models.py (Train Only)<br/>Robust Scale (Train Median/IQR)<br/>1. Median Baseline<br/>2. Carry (≤3h) + Missing Flags<br/>3. Corruption-Augmented Ridge (12×)"]
    SPLIT --> STRESS["stress.py (Test Only)<br/>Paired 10-Seed Corruptions<br/>Dropout · Outage · Drift · Mixed<br/>(Low / Medium / High)"]
    FIT --> EXP["experiment.py<br/>366 Evaluations · 7 Failure Slices<br/>Causal >3h Outage Reliability Flag"]
    STRESS --> EXP
    EXP --> OUT["pipeline.py & plots.py<br/>CSVs · JSON Manifests · 4 PNGs<br/>Self-Contained Offline Dashboard"]
```

---

## Methodology & Leakage Controls

- **Task**: Same-hour `CO(GT)` regression from the 5 `PT08` chemical sensors + `sin(2πh/24)`, `cos(2πh/24)`. Reference-analyzer outputs (`NMHC(GT)`, `C6H6(GT)`, `NOx(GT)`, `NO2(GT)`) are blocked by an explicit schema guard in `Estimator.design()`.
- **Chronological splits without timeline distortion**: Unlabeled hours (`CO(GT) == NaN`, 1,683 total) remain in the sensor grid so causal carry-forward (`limit=3`) always reflects true elapsed clock hours, and are excluded strictly during fitting and scoring.
- **Train-only fitting**: Medians, IQRs, Ridge weights, augmentation offsets, and the high-CO threshold (`P90 = 3.8 mg/m³`) are fit on `train` only.
- **Strategies compared** (all sharing Ridge `alpha = 10.0` per original training observation):
  1. `median` — Baseline replacing missing values immediately with training medians (7 features).
  2. `carry` — Strictly causal forward-fill up to `3h` before median fallback + 5 pre-imputation binary missingness flags (12 features).
  3. `augmented` — Same `carry` preprocessing + 12 deterministic synthetic training replicas (`seed = 8056`) with weekly per-sensor offsets in `±0.50` train IQR and `20%` independent cell dropout, with Ridge `alpha` scaled `13×` to preserve effective regularization.
- **Paired stress design**: 4 corruption scenarios × 3 severities × 10 paired seeds (`[11, 23, 37, 41, 53, 67, 71, 83, 97, 109]`) using `SeedSequence.spawn(3)` so `mixed` reuses the exact dropout masks and drift ramps of single stresses.
- **Exploratory outage-aware reliability flag**: Flags predictions causally when all 5 channels have been unavailable for `> 3` consecutive hours (`outage_flag_hours = 3`, fixed a priori from `carry_hours`; no test retuning).

---

## Measured Results

All numbers below are measured directly from [`artifacts/summary.csv`](artifacts/summary.csv), [`artifacts/reliability.csv`](artifacts/reliability.csv), [`artifacts/worst.csv`](artifacts/worst.csv), and [`artifacts/run.json`](artifacts/run.json) (single-threaded, `threadpool_limits(1)`).

### 1. Core Missingness & Drift Benchmark (All Labeled Hours)

| Condition | Median MAE | Carry + flags MAE | Augmented MAE | Augmented Δ vs Median |
|---|---:|---:|---:|---:|
| **Validation — Observed (Nov–Dec 2004, n=1,319)** | 0.788 | **0.773** | 0.833 | +0.045 |
| **Test — Observed (Jan–Apr 2005, n=2,148)** | 0.681 | 0.678 | **0.637** | **-0.044** |
| **Dropout — High (50% cell drop, 10 seeds)** | 0.813 ± 0.007 | 0.766 ± 0.009 | **0.698 ± 0.004** | **-0.115 ± 0.007** (10/10) |
| **Outage — High (72h/wk all-ch, 10 seeds)** | 0.844 ± 0.017 | 0.843 ± 0.015 | **0.800 ± 0.015** | **-0.044 ± 0.007** (10/10) |
| **Drift — High (±1.50 train IQR, 10 seeds)** | 1.391 ± 0.677 | 1.391 ± 0.675 | **0.969 ± 0.439** | **-0.422 ± 0.434** (9/10) |
| **Mixed — High (50% drop + ±1.50 IQR, 10 seeds)** | 1.190 ± 0.260 | 1.416 ± 0.574 | **0.999 ± 0.382** | **-0.191 ± 0.251** (7/10) |

- **Mechanistic finding**: `carry` helps on random dropout and closer-in-time validation data, but degrades **worse than `median`** under severe `mixed` corruption (`+0.225 ± 0.319` MAE, losing 7/10 seeds) because carrying forward drifted readings amplifies bias on its dominant `PT08.S2` channel (weight `1.46`). `augmented` spreads weight across four sensors (`PT08.S2` drops to `0.56`), reducing drift sensitivity—at the honest cost of slightly higher error on clean validation hours (`+0.045`) and observed high-CO spikes (`1.287` vs `1.254`).

![Same-hour CO estimation under sensor corruption](artifacts/stress.png)

### 2. Exploratory Outage-Aware Reliability Flag (`>3h` All-5-Channel Outage)

*Exploratory evaluation on the existing test split (no test retuning).*

| Test Condition | Coverage ± SD | Flagged Hrs | Augmented MAE (Before → Selective) | Augmented RMSE (Before → Selective) | Missed High-CO (`≥3.8 mg/m³`) |
|---|---:|---:|---:|---:|---:|
| **Observed (real)** | 94.1% | 126 | `0.637 → 0.603` (`-0.034`) | `0.852 → 0.762` (`-0.091`) | 27 / 263 (10.3%) |
| **Dropout — High** | 94.1% ± 0.0% | 126.0 | `0.698 → 0.668` (`-0.031 ± 0.000`) | `0.960 → 0.887` (`-0.073 ± 0.001`) | 27.0 ± 0.0 (10.3%) |
| **Outage — Med (24h/wk)** | 82.6% ± 0.6% | 373.9 | `0.681 → 0.607` (`-0.075 ± 0.011`) | `0.932 → 0.770` (`-0.161 ± 0.024`) | 50.6 ± 9.0 (19.2%) |
| **Outage — High (72h/wk)** | 55.9% ± 1.0% | 947.5 | `0.800 → 0.621` (`-0.180 ± 0.014`) | `1.109 → 0.787` (`-0.322 ± 0.028`) | 124.7 ± 8.4 (47.4%) |
| **Drift — High** | 94.1% ± 0.0% | 126.0 | `0.969 → 0.956` (`-0.014 ± 0.027`) | `1.171 → 1.114` (`-0.057 ± 0.043`) | 27.0 ± 0.0 (10.3%) |
| **Mixed — High** | 94.1% ± 0.0% | 126.0 | `0.999 → 0.987` (`-0.012 ± 0.024`) | `1.250 → 1.205` (`-0.045 ± 0.033`) | 27.0 ± 0.0 (10.3%) |

- Abstaining on `5.9%` of observed test hours removes **15 / 15** top-5 worst errors across all three models (`4.53–6.56 mg/m³` during the Feb 8–11 76h outage), but misses **10.3%** of high-CO events—and an outage-only flag cannot detect silent drift when sensors remain online.

![Outage-aware reliability flag accuracy-coverage tradeoff](artifacts/reliability.png)

### 3. Runtime & Verification Profile

- **Fit time (single-threaded)**: `median` `2.97 ms`, `carry` `2.55 ms`, `augmented` `21.24 ms`.
- **Full end-to-end reproduction** (archive SHA-256 verification, 366 evaluations, selective analysis, 4 PNGs, offline dashboard): `~1.5 s`.
- **Automated tests**: `27 passed, 0 warnings` (`ruff check`: 0 issues), covering data validation, leakage prevention, strict causality, outage-flag boundaries, paired corruption invariants, and bit-for-bit metric determinism.

---

## Repository Map & Documentation

```text
.
├── configs/study.toml          # Single source of truth (checksums, splits, model & stress configs)
├── src/qualityawareml/
│   ├── __init__.py             # Public package exports
│   ├── data.py                 # Strict parser, -200 sentinel mapping, chronological split
│   ├── models.py               # Median, Carry+flags, Augmented Ridge + causal outage flag
│   ├── stress.py               # Paired multi-seed dropout, outage, drift, and mixed stresses
│   ├── experiment.py           # Evaluation, failure slicing, selective reliability metrics
│   ├── plots.py                # 4 publication figures + offline dashboard bundler
│   ├── dashboard.html          # Zero-dependency interactive HTML/SVG inspector template
│   └── pipeline.py             # CLI entrypoint (`qualityawareml`) & manifest writer
├── tests/
│   ├── test_data.py                # Parsing, sentinel translation, chronological split tests
│   ├── test_leakage_and_models.py  # Train-only fitting, causal repair, schema guard tests
│   ├── test_reliability.py         # Outage-flag boundary, causality, selective-metric tests
│   ├── test_stress_and_pipeline.py # Paired corruption invariants & config validation tests
│   └── test_integration.py         # Real UCI audit, bit-for-bit determinism, dashboard JSON test
├── artifacts/                  # Saved aggregate CSVs, JSON manifests, and 4 PNG plots
│                               # (dashboard.html is generated locally via `make reproduce`)
├── docs/
│   ├── REPORT.md               # Full mini research report (results, failure modes, limitations)
│   ├── EXERCISES.md            # Guided hands-on exercises
│   └── dashboard_preview.png   # Screenshot of the offline interactive inspector
├── .github/workflows/ci.yml    # GitHub Actions CI (ruff + pytest + pipeline reproduction)
├── LEARNING_GUIDE.md           # Deep-dive walkthrough & scholarship interview prep Q&A
├── PORTFOLIO_SUMMARY.md        # Concise overview, verified metrics, CV bullets, AI disclosure
├── LICENSE                     # MIT License (code only; UCI dataset excluded)
├── Makefile
├── pyproject.toml
└── uv.lock
```

---

## Known Limitations

1. **Single station, one-year deployment**: Findings reflect one roadside sensor array in an Italian city (Mar 2004 – Apr 2005) and do not automatically generalize across geographies or hardware.
2. **Linear model family & excluded weather channels**: Restricting to Ridge on the 5 chemical sensors keeps mechanisms transparent, but excludes nonlinear interactions and `T`/`RH`/`AH` (which share the exact same 366 outage hours).
3. **Seasonal negative bias (`-0.46` to `-0.76 mg/m³`)**: Spring–autumn training vs. winter–spring evaluation causes persistent underprediction that static offline augmentation cannot eliminate without periodic recalibration.
4. **Exploratory outage-flag evaluation & drift blind spot**: The `>3h` flag was evaluated exploratorily on the existing test split (without retuning) and does not catch silent sensor drift while channels remain online.

---

## Authorship, AI-Assistance Disclosure & License

- **Author**: `s8i-sys` — problem formulation, experimental constraints (chronological splits, leakage prevention, exploratory outage-flag design without test retuning), review, and local verification.
- **AI Assistance**: An AI coding assistant was used interactively to help scaffold and refine source modules, tests, visualizations, the offline dashboard template, and documentation. All metrics reported in this repository are measured outputs from real local executions (`make check`), not fabricated or extrapolated numbers. See [`PORTFOLIO_SUMMARY.md`](PORTFOLIO_SUMMARY.md) for a fuller breakdown.
- **License**: Original source code and documentation are released under the [MIT License](LICENSE). The UCI Air Quality dataset is **not** redistributed in this repository and remains subject to UCI's research-only, non-commercial terms.

---

## Dataset Provenance & Citation

- **Source**: [UCI Machine Learning Repository — Air Quality (ID 360)](https://archive.ics.uci.edu/dataset/360/air%20quality)
- **Archive SHA-256**: `d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a`
- **CSV (`AirQualityUCI.csv`) SHA-256**: `13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996`
- **Observed coverage**: **9,357** consecutive hourly records (`2004-03-10 18:00` to `2005-04-04 14:00`) + 114 blank trailing rows and 2 empty trailing columns. (UCI's catalog summary states "9,358 instances" and "March 2004 to February 2005"; this discrepancy is documented and strictly validated in `artifacts/audit.json`.)
- **License**: Research purposes only; commercial use is excluded per UCI terms.

**Required Citation**:
> S. De Vito, E. Massera, M. Piga, L. Martinotto, and G. Di Francia, *"On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario,"* Sensors and Actuators B: Chemical, vol. 129, no. 2, pp. 750–757, 2008. DOI: `10.1016/j.snb.2007.09.060`.
> Dataset: Saverio De Vito (2008), *Air Quality*, UCI Machine Learning Repository. DOI: `10.24432/C59K5F`.
