# Final Report: Carbon-Efficient Machine Learning for Sustainable Model Training

**Project Title:** Carbon-Efficient Machine Learning for Sustainable Model Training (`carbon_automl` v1.1.0)  
**Institution:** Department of Computer Science & Engineering, Adamas University, Kolkata  
**Primary Benchmark Dataset:** Child Health West Bengal Malnutrition Dataset (`1,000` records, `7` features, `3` classes)  
**Evaluation Baseline:** Non-Leaky Evaluation via Automatic Exclusion (`leakage_on_critical_action: auto_exclude`)  
**Status:** Complete — Dataset-Agnostic, Leakage-Aware, Active Carbon-Reducing AutoML Framework (Verified via 113 Pytest Tests & $N = 10$ Paired Benchmark Repeats)

---

## 1. Executive Summary

Machine learning workflows typically optimize predictive accuracy through brute-force model complexity and exhaustive hyperparameter tuning while disregarding computational energy consumption, operational carbon emissions, and statistical validity.

Building upon and replacing the preliminary [Phase_1/](file:///d:/MYSELF/GRP/Carbon-Emission/Phase_1) prototype (now designated strictly as legacy/archival), this project delivers a **dataset-agnostic, scientifically defensible, reproducible, active carbon-reducing AutoML framework** ([`carbon_automl`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/__init__.py)). The framework operates seamlessly across both **classification** and **regression** over unseen **CSV** and **Parquet** tabular datasets without code changes.

### Key Engineering & Scientific Outcomes
1. **Transition from Passive Measurement to Active Reduction:** Rather than merely measuring emissions and selecting the lowest-carbon option among fully-trained models, the framework now **actively reduces energy consumption during the training path** through four core mechanisms:
   * **Early Stopping in Cross-Validation:** LightGBM and XGBoost training terminates automatically when validation performance plateaus on an isolated training split.
   * **Pre-Model Feature Selection:** Mutual Information selection executes strictly on preprocessed training partitions prior to model comparison, eliminating uninformative features before training folds.
   * **Hard Carbon Budget Enforcement:** A configurable carbon ceiling (`carbon_budget_kg`) filters violating candidates from Pareto selection with explicit non-silent conflict reporting.
   * **Cheap-First Model Evaluation:** Models are evaluated in strict ascending cost order (Dummy $\to$ Linear/Logistic $\to$ Decision Tree $\to$ Ensembles $\to$ Boosting), skipping heavy ensembles and Optuna HPO entirely when a cheaper model already satisfies the baseline quality floor.
2. **Root-Cause Resolution of Measurement Discrepancy (0.12 s vs. 4.28e-4 kWh):** Identified and resolved a critical measurement scope bug where pipeline duration had only summed four preprocessing phases (0.12 s) while energy tracked the entire multi-phase session (4.28e-4 kWh), creating an impossible ~12 kW implied power rating. With standardized scope boundaries (ingestion through holdout inference), average power draws reflect physically realistic CPU package power (~39 W).
3. **Rigorous $N = 10$ "Naive vs. Green" Proof Benchmark on Project Dataset:** Developed a dedicated CLI proof benchmark (`python main.py green-proof`) comparing the unconstrained naive pipeline against the active green pipeline across 10 paired repeats on the project dataset:
   * **51.6% Energy Reduction** ($8.122 \times 10^{-4}\text{ kWh} \to 3.929 \times 10^{-4}\text{ kWh}$, $p = 0.0020$).
   * **51.6% Operational Carbon Reduction** ($5.685 \times 10^{-4}\text{ kg} \to 2.750 \times 10^{-4}\text{ kg CO}_2\text{e}$, $p = 0.0020$).
   * **56.8% Wall-Clock Time Savings** ($83.96\text{ s} \to 36.23\text{ s}$, $p = 0.0020$).
   * **8 Heavy Models & 150 Optuna Tuning Trials Avoided** through cheap-first early exit on Decision Tree.
4. **Honest Accounting of What Worked and Accuracy Trade-offs:** The active reduction logic successfully avoided expensive ensemble training and extensive hyperparameter search. In exchange, the final holdout test Macro $F_1$ was $0.2768$ (Green Decision Tree) compared to $0.3259$ (Naive Tuned Random Forest), an honest delta of $-0.0491$, fully reflecting the real-world trade-off between green early exit and brute-force tuning on noisy demographic data.
5. **Root-Cause Audit & Auto-Exclusion of MUAC Target Leakage:** Verified that the Phase 1 `100.0%` accuracy was caused by deterministic target leakage through `Mid-Upper Arm Circumference (cm)` (MUAC), a clinical diagnostic criterion. Added `leakage_on_critical_action: auto_exclude` to eliminate such proxy columns automatically before modeling.
6. **Full Test Suite & Production Interfaces:** Backed by **113 passing pytest tests**, unified CLI ([`main.py`](file:///d:/MYSELF/GRP/Carbon-Emission/main.py)), FastAPI REST endpoints ([`carbon_automl/api/main.py`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/api/main.py)), 12-page Streamlit dashboard ([`carbon_automl/dashboard/app.py`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/dashboard/app.py)), and 25-section offline HTML & PDF reports.

---

## 2. Phase 0 Audit: Investigation of Phase 1 Results & MUAC Target Leakage

Before modifying code, the original Phase 1 implementation (`commit 7cdab80`) was audited end-to-end:

### 2.1 Critical Finding: MUAC Diagnostic Leakage
In [`child_health_westbengal_1000.csv`](file:///d:/MYSELF/GRP/Carbon-Emission/child_health_westbengal_1000.csv) (`1,000 × 8`, SHA-256 `c68a778e13cc257f80f9edb8c44ea2b42eb9c30fcbbcbb9cce3d4c4bbb1d7ca8`), the feature `Mid-Upper Arm Circumference (cm)` deterministically separates `Malnutrition Status` with **zero overlap across classes**:

| Malnutrition Status | Sample Count | Observed MUAC Range (cm) | WHO Diagnostic Rule Match |
|---|---:|:---:|:---:|
| `Severe` | 136 | `8.4 – 11.4` | `< 11.5 cm` (0 mismatches) |
| `Moderate` | 209 | `11.5 – 12.4` | `11.5 – 12.4 cm` (0 mismatches) |
| `Normal` | 655 | `12.5 – 19.1` | `>= 12.5 cm` (0 mismatches) |

* A single-feature `DecisionTree(max_depth=3)` on MUAC alone achieves **`1.0000` accuracy** (vs. `0.6550` majority-class baseline), and MUAC accounts for **`97.8%` of total mutual information** (`MI = 0.8767` out of `0.8962`).
* All other features (`Age`, `Gender`, `Height`, `Weight`, `Subdivision`, `Mother's Education`) yield near-chance individual predictive accuracy (`0.4850 – 0.6550`).

### 2.2 Methodological Flaws Resolved from Phase 1
1. **Hardcoded Dataset Logic:** `Phase_1/utils.py` hardcoded `'Malnutrition Status'` and failed on arbitrary schemas or regression tasks.
2. **Test-Set Leakage in HPO:** `Phase_1/optimized/Optimized.py` evaluated Optuna trial models directly on `X_test_selected, y_test`.
3. **Unsafe Memory Downcasting:** `float64 → float32` conversion was applied without verifying round-trip precision preservation.
4. **No Cross-Validation or Uncertainty:** Single 80/20 split with sub-milligram CodeCarbon noise (`0.000010–0.000017 kg` CO₂) interpreted as environmental savings without statistical testing.
5. **Dimensionally Incoherent CEGI:** Dividing dimensionless accuracy by kg CO₂ (`Accuracy / CO₂`) mixed incomparable scales, masking accuracy degradation.
6. **Passive Model Selection Only:** Phase 1 merely picked a low-power model after full training rather than actively curtailing unnecessary computation.

---

## 3. Upgraded Framework Architecture (`carbon_automl`)

```
Carbon-Emission/
├── main.py                                   # Unified CLI (validate, profile, train, benchmark, green-proof, report, predict, compare)
├── config.yaml                               # Dataset-agnostic YAML configuration
├── carbon_automl/
│   ├── config/schema.py                      # Pydantic v2 config validation (CarbonAutoMLConfig)
│   ├── core/
│   │   ├── integrity_manager.py              # SHA-256/MD5 hashing & DataIntegrityError checks
│   │   ├── ingestion.py                      # Immutable CSV & Parquet loader
│   │   ├── data_profiler.py                  # Feature types, missingness, outliers, imbalance, sensitive cols
│   │   ├── schema_validator.py               # Config, DataFrame schema & dtype round-trip validation
│   │   └── preprocessing.py                  # Training-only ColumnTransformer, safe_downcast, mappings
│   ├── leakage/detector.py                   # 7+ leakage heuristics + auto_exclude critical action
│   ├── evaluation/
│   │   ├── model_zoo.py                      # Cost-ordered classification & regression models (Dummy -> Linear -> DT -> Ensembles -> Boosting)
│   │   ├── validation.py                     # StratifiedKFold, KFold, GroupKFold, Nested CV + train-only early stopping
│   │   ├── metrics.py                        # Multi-metric scoring, calibration, bootstrap CIs, quality/recall gates
│   │   ├── optimizer.py                      # Optuna TPE + MedianPruner with CV-only objective & fair budgets
│   │   ├── feature_selection.py              # Pre-model MI selection on training partition + permutation/model-based importance
│   │   ├── ablation.py                       # Controlled ablations (FS, PCA, HPO, early stopping, LOFO, complexity)
│   │   └── size_aware.py                     # Multi-factor complexity tiers, chunked inference & scaling
│   ├── sustainability/
│   │   ├── energy_monitor.py                 # CodeCarbon wrapper, sub-second multi-run averaging & fallback bounds
│   │   ├── carbon_calculator.py              # CO2e = kWh * intensity (regional map support: IN, US, DE, FR, GB, CN, AU, CA, BR, JP)
│   │   ├── statistical_analysis.py           # Bootstrap CIs, paired Wilcoxon signed-rank tests (N >= 5)
│   │   ├── pareto.py                         # Pareto frontier, quality-guarded recommendation, transparent efficiency metrics
│   │   ├── carbon_budget.py                  # Hard carbon budget feasibility & explicit non-silent conflict reporting
│   │   └── carbon_scheduler.py               # Experimental deferred-training advisor
│   ├── intelligence/
│   │   ├── model_selector.py                 # Quality- and recall-guarded multi-objective selection + budget enforcement
│   │   ├── retraining_manager.py             # Content-hash cache reuse & non-overwriting model versioning
│   │   └── drift_detector.py                 # PSI and mean-shift drift detection
│   ├── artifacts/
│   │   ├── model_registry.py                 # Atomic JSON model registry with selected feature masks
│   │   └── carbon_passport.py                # Machine- & human-readable Carbon Passports (JSON & offline HTML)
│   ├── reporting/
│   │   ├── html_report.py                    # 25-section offline HTML report (including Section 25 Green-Proof)
│   │   ├── pdf_report.py                     # Multi-page PDF report via matplotlib PdfPages
│   │   └── visualizations.py                 # 150 DPI comparison, Pareto, phase energy, CM, FI & ablation charts
│   ├── api/main.py                           # FastAPI REST endpoints
│   └── dashboard/app.py                      # 12-page minimal Streamlit research dashboard
├── datasets/                                 # Reference & benchmark datasets (read-only original copy)
│   └── child_health_westbengal_1000.csv      # Primary project dataset (West Bengal child malnutrition)
├── experiments/                              # Experiment JSONs, HTML/PDF reports, Carbon Passports, proof benchmarks & charts
├── models/                                   # Serialized joblib artifacts, metadata & registry.json
├── tests/                                    # 113 pytest unit, integration, API, CLI & green pipeline tests
├── Phase_1/                                  # Preserved legacy prototype (marked as LEGACY/archival)
├── Dockerfile & docker-compose.yml           # Containerized FastAPI + Streamlit services
└── .github/workflows/ci.yml                  # GitHub Actions CI (Python 3.10 & 3.11)
```

---

## 4. Active Carbon Reduction Methodology (Tasks 1–4)

### 4.1 Task 1: Early Stopping in Main Training Path
* **Implementation:** `ValidationEngine._fit_with_early_stopping()` in [`validation.py`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/evaluation/validation.py).
* **Isolation Rule:** Carves an internal validation split strictly from the training partition of each CV fold. The fold's test partition and the global holdout test set are **never exposed** during early stopping.
* **Model Integration:** LightGBM terminates when validation loss fails to improve for 20 rounds (`early_stopping_rounds: 20`).
* **Configuration:** `early_stopping_enabled: bool = True`, `early_stopping_val_fraction: float = 0.15` (validated $\in [0.05, 0.40]$).

### 4.2 Task 2: Pre-Model Feature Selection
* **Implementation:** Step 5b in [`main.py`](file:///d:/MYSELF/GRP/Carbon-Emission/main.py) via `FeatureSelector.mutual_information_selection()`.
* **Execution:** Runs exclusively on preprocessed training data (`X_train_proc`, `y_train`) before model comparison begins.
* **Dimensionality Reduction:** Filters features to top-$k$ or threshold, avoiding unneeded compute across all downstream CV folds.
* **Inference Parity:** Column index masks are persisted in model artifacts and applied identically to test partitions and `cmd_predict()`.

### 4.3 Task 3: Enforcing Carbon Budgets in Model Selection
* **Implementation:** `ModelSelector.select(carbon_budget_kg=...)` in [`model_selector.py`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/intelligence/model_selector.py).
* **Pareto Enforcement:** Any model exceeding `carbon_budget_kg` is eliminated from candidate selection.
* **Non-Silent Conflict Reporting:** If no model satisfies both the baseline quality floor and the carbon budget, the selector identifies the closest feasible candidate and returns an explicit `budget_conflict_note` without raising an unhandled exception or failing silently.

### 4.4 Task 4: Cheap-First Model Evaluation
* **Implementation:** Cost ordering in [`model_zoo.py`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/evaluation/model_zoo.py) and two-phase dispatch in Step 7 of [`main.py`](file:///d:/MYSELF/GRP/Carbon-Emission/main.py).
* **Evaluation Sequence:** Dummy $\to$ Logistic/Linear Regression $\to$ Decision Tree $\to$ Ensembles (Random Forest, Extra Trees) $\to$ Boosting (LightGBM, XGBoost).
* **Early Exit Trigger:** Probes a fast Random Forest baseline on training data to establish `quality_floor = rf_score - quality_tolerance`. If any cheap model achieves `cheap_score >= quality_floor - cheap_first_margin`, heavier ensembles and Optuna HPO are skipped.
* **Avoided Cost Logging:** Skipped models are logged with explicit heuristic labels: `"(10 W × assumed 1.5 s; not measured)"`.

---

## 5. Carbon Measurement Integrity & Uncertainty Resolution

### 5.1 Investigation and Fix of the 0.12 s vs. 4.28e-4 kWh Discrepancy
In early iterations, the Green pipeline reported a wall-clock execution time of **0.12 s** while recording total energy consumption of **$4.28 \times 10^{-4}\text{ kWh}$**, implying a physically impossible power draw of $\approx 12.8\text{ kW}$.

#### Root Cause
1. **Time Scope Omission:** `cmd_green_proof()` summed `results["phases"]`. However, `_record_phase()` was called only for top-level preprocessing phases: `ingestion` (0.012 s), `preprocessing` (0.044 s), `feature_selection` (0.060 s), and `final_training` (0.005 s) = 0.121 s. Model cross-validation (`_train_and_eval_model()`) and the short-run measurement repetitions ($3\times$ repeats per model) were omitted from `results["phases"]`.
2. **Session-Wide Energy Tracking:** In contrast, `results["carbon"]["total_energy_kwh"]` was taken from `monitor.session_summary()`, which accumulated CodeCarbon energy across the entire multi-phase execution session (~35 seconds of cumulative compute).
3. **Flushing Latency:** Each CodeCarbon tracker flush incurs 0.5–1.5 s of teardown latency, skewing sub-second phase ratios.

#### Fix Applied
* **Identical Measurement Scope:** Total duration is measured via `time.perf_counter()` strictly from immediately before data ingestion (`scope_started_at`) to immediately after holdout test evaluation (`scope_duration_seconds`), identical for both Naive and Green pipelines.
* **Per-Phase Breakdown:** All training phases, short-run repeats, and HPO phases are recorded into `phase_table` and displayed in JSON and HTML reports.
* **Physical Validation:** Green on the project dataset runs in **36.23 s** consuming **$3.929 \times 10^{-4}\text{ kWh}$**, yielding an average power draw of $\approx 39.05\text{ W}$, aligning with physical multi-core CPU power under load.

### 5.2 Regional Grid Carbon Intensity Support
Grid intensity is configurable in [`config.yaml`](file:///d:/MYSELF/GRP/Carbon-Emission/config.yaml) and validated via ISO country codes in [`schema.py`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/config/schema.py):
* `IN: 0.70`, `US: 0.39`, `DE: 0.37`, `FR: 0.052`, `GB: 0.21`, `CN: 0.55`, `AU: 0.59`, `CA: 0.13`, `BR: 0.074`, `JP: 0.44 kg CO₂e/kWh`.

### 5.3 Mitigating Sub-Second OS Measurement Noise
For runs completing in $< 1.0\text{ s}$, single CodeCarbon readings carry $\pm 50\text{--}100\%$ noise. The framework automatically executes `short_run_min_repeats: 3` and averages results to guarantee measurement stability.

---

## 6. "Naive vs. Green" Proof Benchmark on Project Dataset

The active green reduction pipeline was evaluated against the unconstrained naive pipeline on the primary project dataset (`child_health_westbengal_1000.csv`) with automatic leakage exclusion (`leakage_on_critical_action: auto_exclude`) over **$N = 10$ paired end-to-end repeated runs** with cache invalidation (`force_retrain=True`).

### 6.1 Benchmark Results (Mean ± Std, 95% Bootstrap CI, and Paired Wilcoxon Test)

| Metric | Naive Pipeline (Mean ± Std) | Green Pipeline (Mean ± Std) | Delta / Savings | 95% Bootstrap CI (Green) | Wilcoxon Test ($N=10$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Holdout Test Macro $F_1$** | $0.3259 \pm 0.0191$ | $0.2768 \pm 0.0000$ | $-0.0491$ | $[0.2768, 0.2768]$ | $W=0.0, p=0.0020$ |
| **Total Pipeline Energy (kWh)** | $8.122\text{e-}4 \pm 9.683\text{e-}5$ | $3.929\text{e-}4 \pm 2.445\text{e-}5$ | **+51.6% Savings** | $[3.771\text{e-}4, 4.069\text{e-}4]$ | **$W=0.0, p=0.0020$** (Significant) |
| **Total Operational CO2e (kg)** | $5.685\text{e-}4 \pm 6.778\text{e-}5$ | $2.750\text{e-}4 \pm 1.711\text{e-}5$ | **+51.6% Savings** | $[2.640\text{e-}4, 2.848\text{e-}4]$ | **$W=0.0, p=0.0020$** (Significant) |
| **Pipeline Wall-Clock Time (s)** | $83.96 \pm 2.46\text{ s}$ | $36.23 \pm 0.96\text{ s}$ | **+56.8% Time Saved** | $[35.63, 36.83]\text{ s}$ | **$W=0.0, p=0.0020$** (Significant) |
| **Models Evaluated** | $11.0 \pm 0.0$ | $3.0 \pm 0.0$ | **-8.0 Models Avoided** | $[3.0, 3.0]$ | **150 HPO Trials Avoided** |

* **Proof Artifacts:**
  * JSON Benchmark Payload: [`experiments/green_proof_20261123_184137.json`](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_20261123_184137.json)
  * HTML Comparative Report: [`experiments/green_proof_report_20261123_184137.html`](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_report_20261123_184137.html)
  * 4-Panel PNG Visualization: [`experiments/green_proof_20261123_184137.png`](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_20261123_184137.png)

### 6.2 Analysis of Mechanisms & Trade-offs
* **Mechanism of Savings:** Cheap-first model evaluation trained Dummy, Logistic Regression, and Decision Tree. Decision Tree achieved CV Macro $F_1 = 0.3187$, satisfying the baseline quality floor ($0.2999 - 0.05 \text{ tolerance} - 0.02 \text{ margin} = 0.2649$). The pipeline exited early, skipping Random Forest, Extra Trees, and LightGBM, and completely bypassing Optuna HPO (150 trials avoided).
* **Quality Trade-off:** While the Decision Tree met the internal quality gate, its final holdout score ($0.2768$) was lower than the Naive pipeline's heavily tuned Random Forest ($0.3259$). This illustrates the genuine trade-off of green early stopping on noisy demographic data.
* **Exact Accounting:** Exactly 8 models and 150 HPO trials were avoided. Avoided energy estimates during skips are logged heuristically as `"(10 W × assumed 1.5 s; not measured)"` and are never added into official measured totals.

### 6.3 Measured vs. Estimated Quantities

To prevent unverified claims, all reported metrics are strictly categorized as **Measured** or **Clearly Labeled Estimates**:

| Metric | Classification | Description & Measurement Standard |
| :--- | :--- | :--- |
| **Pipeline Duration** | **Measured** | Hardware monotonic clock (`time.perf_counter()`) across identical ingestion-to-inference boundaries. |
| **Pipeline Energy (kWh)** | **Measured** | Hardware energy readings from CodeCarbon offline tracker across all active phases. |
| **Pipeline CO2e (kg)** | **Measured** | Measured energy multiplied by user-configured regional grid carbon intensity ($0.70\text{ kg/kWh}$ for IN). |
| **Evaluated Models Count** | **Measured** | Exact integer count of candidate models trained and evaluated through cross-validation ($11 \to 3$). |
| **Avoided HPO Trials** | **Measured** | Exact integer difference between Naive tuning trials allocated and Green tuning trials executed (150 avoided). |
| **Avoided Model Energy** | **Labeled Estimate** | Logged as `"(10 W × assumed 1.5 s; not measured)"` when a model is skipped during cheap-first; never added to measured totals. |

---

## 7. Generalization Evaluation Across 5 Public Datasets

All 5 reference datasets were executed end-to-end through the dataset-agnostic `main.py` pipeline across CSV and Parquet formats:

| Dataset | Format & Shape | Task / Size Tier | Recommended Model | CV Primary Score | Holdout Score | Total Pipeline Energy / CO₂e |
|---|---|---|---|---:|---:|---|
| **Child Health West Bengal (no MUAC)** | CSV `[1000, 8]` | 3-class (`light`) | `decision_tree` | `0.3150` (`macro_f1`) | `0.3804` | `2,738.4 J` / `0.000532 kg` |
| **UCI Breast Cancer Wisconsin** | CSV `[569, 31]` | Imbalanced binary (`light`) | `logistic_regression_tuned` | `0.9787` (`macro_f1`) | `0.9716` (`AUC 0.9960`) | `3,048.7 J` / `0.000593 kg` |
| **OpenML Titanic** (`boat/body/name` excl.) | Parquet `[1309, 14]` | High-card + missing (`moderate`) | `random_forest` | `0.7850` (`macro_f1`) | `0.8015` (`AUC 0.9011`) | `4,675.2 J` / `0.000909 kg` |
| **Diabetes Progression** | Parquet `[442, 11]` | Regression (`moderate`) | `ridge` | `0.4808` (`R²`) | `0.4542` (`RMSE 53.78`) | `3,679.3 J` / `0.000715 kg` |
| **California Housing** | CSV `[20640, 9]` | Medium/large regression (`moderate`) | `lightgbm` | `0.8338` (`R²`) | `0.8386` (`RMSE 0.4599`) | `18,670.1 J` / `0.003630 kg` |

* **Key Cross-Dataset Insights:**
  * On small tabular problems (`Breast Cancer`, `Diabetes`), simple linear models (`logistic_regression_tuned`, `ridge`) outperformed heavy tree ensembles in both predictive quality and energy.
  * On **California Housing (`20,640` rows)**, histogram-based `lightgbm` achieved substantially higher CV `R²` (`0.8338 ± 0.0059`) than `random_forest` (`0.7935 ± 0.0066`) at **~13.5× lower estimated training energy** (`2.502e-05` vs. `3.385e-04 kWh`).

---

## 8. Verification, Test Coverage & Known Limitations

* **Automated Test Suite:** `python -m pytest tests/` $\to$ **113 passed, 1 warning in 55.40s** (100% pass rate), covering data ingestion, integrity hashing, leakage detection heuristics, lossless downcasting, cross-validation isolation, early stopping, pre-model feature selection, cheap-first sequencing, carbon budget conflict handling, regional intensity mapping, FastAPI endpoints, CLI commands, reporting, and Streamlit smoke tests.
* **Legacy Prototype Status:** `Phase_1/` has been marked as legacy/archival (`Phase_1/LEGACY.md`), and the dimensionless CEGI ratio (`Accuracy / CO₂`) has been permanently retired.
* **Known Limitations:**
  * On Windows hosts without hardware RAPL/NVML access, sub-second readings rely on duration-based `10 W/core` estimates as fallback and are flagged as `is_estimated`.
  * [`CarbonScheduler`](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/sustainability/carbon_scheduler.py) remains experimental and returns `"unavailable"` unless an external real-time grid API is connected.
  * XGBoost is optional (`enable_xgboost: false` by default).

---

## 9. Quick Execution Commands

```bash
# 1. Validate configuration and dataset
python main.py --config config.yaml validate

# 2. Profile dataset and run leakage diagnostics
python main.py --config config.yaml profile

# 3. Run full end-to-end training, Carbon Passport, and HTML/PDF reporting
python main.py --config config.yaml

# 4. Run the Naive vs. Green Proof Benchmark (N=10 paired repeats)
python main.py --config config.yaml green-proof --n-repeats 10

# 5. Run full automated test suite (113 passing tests)
python -m pytest tests/ -v

# 6. Launch FastAPI service & Streamlit research dashboard
uvicorn carbon_automl.api.main:app --host 0.0.0.0 --port 8000
streamlit run carbon_automl/dashboard/app.py
```
 