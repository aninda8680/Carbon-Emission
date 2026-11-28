# Presentation Guide — Carbon-Aware AutoML Framework (`carbon_automl`)

> **Updated for Phase 2 (`carbon_automl` v1.0.0)** — Reflects the dataset-agnostic AutoML upgrade, Phase 0 MUAC leakage discovery, honest carbon accounting, cross-dataset evaluation, and production interfaces.

---

## 📋 Complete Presentation Sections

### 1. Abstract

Machine learning pipelines traditionally optimize predictive performance without accounting for energy consumption, carbon emissions, or silent evaluation leakage. Starting from an initial Phase 1 prototype (`Phase_1/`) on the West Bengal Child Health dataset (`1,000` records, `7` features), this project upgrades the work into **`carbon_automl`**: a dataset-agnostic, scientifically defensible, reproducible, carbon-aware AutoML framework supporting tabular classification and regression across unseen **CSV** and **Parquet** datasets.

Our Phase 0 audit uncovered a critical scientific flaw in the preliminary `100.0%` accuracy: `Mid-Upper Arm Circumference (cm)` (MUAC) deterministically defines the `Malnutrition Status` target classes with zero overlap (`Severe < 11.5`, `Moderate 11.5–12.4`, `Normal >= 12.5` cm), constituting diagnostic target leakage (`97.8%` of mutual information). Rather than hiding this artifact, we engineered automated leakage diagnostics, cryptographic dataset integrity checks (SHA-256/MD5), lossless dtype downcasting validation, training-only preprocessing, isolated holdout evaluation, and CV-only Optuna hyperparameter tuning with fair trial budgets.

To replace the dimensionally incoherent `CEGI = Accuracy / CO₂` ratio, `carbon_automl` introduces Pareto-frontier multi-objective selection constrained by configurable quality and per-class recall tolerances (`quality_tolerance = 0.005`), per-phase energy monitoring (kWh and Joules) with explicit uncertainty bounds (`±50–100%` for sub-second workloads), Bonferroni-corrected Wilcoxon statistical tests, Carbon Budget Optimization, Model Carbon Passports (JSON/HTML), hash-based retraining avoidance, a CLI (`main.py`), a FastAPI service, and a 12-page Streamlit dashboard—verified across **5 public datasets**, **10k–1M synthetic scaling**, and **104 passing pytest tests**.

---

### 2. Introduction

Modern machine learning adoption has expanded rapidly across healthcare, finance, and scientific computing, bringing growing computational energy demands and carbon footprints. While foundational studies have highlighted the massive energy cost of deep neural networks, everyday tabular ML workflows also waste substantial compute through unvalidated hyperparameter searches, overly complex ensembles on simple data, redundant feature evaluations, and repeated retraining when identical datasets are merely renamed.

At the same time, Green AI claims in applied ML often suffer from two opposite failure modes: (1) claiming energy reductions without statistical significance or on sub-second workloads dominated by background OS noise, or (2) recommending low-energy models that silently violate predictive quality or critical-class recall requirements.

This project bridges both gaps. It transforms an academic prototype into a rigorous engineering and research framework designed around one central question: **How can we achieve the best justified predictive performance with the least justified computational energy and carbon emissions, without compromising data integrity or scientific validity?**

---

### 3. Objectives

1. **Conduct a Rigorous Phase 0 Audit:** Reproduce and audit the original `Phase_1/` scripts, investigate the suspicious `100%` accuracy, and preserve the original code and dataset (`commit 7cdab80`, SHA-256 `c68a778e...`).
2. **Enforce Non-Negotiable Data Integrity:** Maintain immutable source datasets, record cryptographic fingerprints, validate lossless `float64 → float32` downcasting via round-trip checks, fit all preprocessors strictly on training splits, and preserve feature mappings.
3. **Build a Universal Dataset & Leakage Engine:** Support unseen CSV and Parquet files for binary/multiclass classification and regression via `config.yaml`, alongside 7+ automated leakage heuristics that flag suspicious predictors without silently deleting data.
4. **Ensure Scientifically Defensible Evaluation:** Implement Stratified, K-Fold, Group, StratifiedGroup, Time-Series, and Nested CV; fair-budget CV-only Optuna HPO; calibration metrics; controlled ablations; and complexity-aware scaling (`SizeAwareOptimizer`).
5. **Deliver Honest Green AI Accounting & Intelligence:** Measure per-phase energy (kWh & Joules), document regional grid intensity (`0.7 kg CO₂e/kWh` default) and measurement uncertainty, replace raw CEGI with quality-guarded Pareto selection, generate JSON/HTML Model Carbon Passports, and avoid redundant retraining via content hashing.
6. **Deploy Production Interfaces & Automated Verification:** Ship a unified CLI (`main.py`), FastAPI REST API, 12-page Streamlit dashboard, offline 24-section HTML/PDF reports, Docker Compose, GitHub Actions CI, and a comprehensive pytest suite.

---

### 4. Problem Statement

Conventional ML pipelines and naive "Green ML" scripts fail across four core dimensions:

1. **Silent Data & Evaluation Leakage:** Evaluating hyperparameter trials on the held-out test set, fitting scalers/selectors before splitting, or training on deterministic diagnostic proxies (such as MUAC) inflates accuracy to artificial levels (`100%`) and invalidates optimization comparisons.
2. **Unchecked Quality Trade-offs:** Purely minimizing compute or ranking models by arbitrary composite ratios (`Accuracy / CO₂`) can recommend models that fail critical domain requirements (such as severe-class recall in healthcare).
3. **Unverified Carbon Claims:** Sub-second training runs on small datasets (~1,000 rows) produce microgram-level CO₂ readings dominated by OS background noise; treating jitter (`12 µg` vs `10 µg`, or `17 µg` on minimal models) as real environmental savings misleads stakeholders.
4. **Lack of Reproducibility & Reuse:** Hardcoded scripts without schema validation, artifact registries, or content-hash caching force full retraining whenever files are renamed or rerun, wasting compute and preventing auditability.

---

### 5. Research Gap

Existing Green AI literature largely focuses on large-scale deep learning or single-technique studies in isolation. Practical tabular AutoML frameworks rarely integrate:
- **Leakage detection alongside carbon accounting**, preventing teams from optimizing energy on invalid proxy features;
- **Strict quality-tolerance and critical-class recall gates** integrated directly into Pareto-optimal model recommendation;
- **Statistical validation and honest uncertainty communication** (Bonferroni-corrected Wilcoxon tests and explicit `MEASURED` / `ESTIMATED` / `CALCULATED` provenance labels) for small-to-medium workloads;
- **Size- and complexity-aware adaptation** demonstrating when simple linear models or shallow trees beat heavy ensembles, versus when histogram-based LightGBM genuinely reduces energy at scale;
- **Operational lifecycle controls** including Model Carbon Passports, carbon budget conflict reporting, and content-hash retraining avoidance.

---

### 6. Literature Review & Scientific Foundations

1. **Strubell et al. (2019)** — *Energy and Policy Considerations for Deep Learning in NLP* (ACL 2019): Quantified lifecycle compute emissions and motivated transparent energy reporting in ML.
2. **Schwartz et al. (2020)** — *Green AI* (Communications of the ACM): Advocated reporting accuracy alongside computational cost and moving beyond "Red AI" accuracy-at-all-costs benchmarking.
3. **Patterson et al. (2021)** — *Carbon Emissions and Large Neural Network Training* (arXiv:2104.10350): Highlighted how algorithm, hardware, and grid carbon intensity interact—motivating our explicit separation of measured energy from grid-intensity assumptions.
4. **Ke et al. (2017)** — *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* (NeurIPS 30): Introduced histogram-based splitting; our experiments verify its advantage empirically at scale (`20,640`-row California Housing: `13.5×` lower training energy than RandomForest with higher `R²`), while showing simple linear/tree models win on tiny datasets.
5. **Henderson et al. (2020)** — *Towards the Systematic Reporting of the Energy and Carbon Footprints of Machine Learning* (JMLR 21): Established standardized reporting boundaries, hardware disclosures, and uncertainty caveats.
6. **Guyon & Elisseeff (2003)** & **Prechelt (1998)** — Feature selection (mutual information / permutation) and early stopping foundations, which our `AblationAnalyzer` tests rigorously inside training folds rather than assuming they always help.

---

### 7. Datasets & Phase 0 Leakage Audit

#### 7.1 Original Malnutrition Dataset Audit
- **Source:** [`datasets/child_health_westbengal_1000.csv`](datasets/child_health_westbengal_1000.csv) (`1,000` rows, `7` features + `Malnutrition Status`, SHA-256: `c68a778e13cc257f80f9edb8c44ea2b42eb9c30fcbbcbb9cce3d4c4bbb1d7ca8`).
- **Leakage Discovery:** `LeakageDetector` flagged `Mid-Upper Arm Circumference (cm)` with **3 warnings** (`single_feature_performance`: `1.0000` DecisionTree accuracy vs. `0.6550` Dummy baseline; `perfect_range_separation`: `Severe [8.4, 11.4]`, `Moderate [11.5, 12.4]`, `Normal [12.5, 19.1]`; `mutual_information_anomaly`: `97.8%` of total MI).
- **Important Principle:** `carbon_automl` **never silently drops** leaky columns; it surfaces prominent warnings so the researcher makes an explicit, documented decision in `config.yaml` (`exclude_columns`).

#### 7.2 Cross-Dataset Benchmark Suite (5 Public Datasets)
To prove dataset-agnostic behavior across **CSV** and **Parquet**, classification and regression:
1. **Child Health West Bengal (MUAC excluded)** — CSV `[1000, 8]`, 3-class mixed features (`light` tier).
2. **UCI Breast Cancer Wisconsin** — CSV `[569, 31]`, imbalanced binary classification (`light` tier).
3. **OpenML Titanic (`boat/body/name` excluded)** — Parquet `[1309, 14]`, high-cardinality categorical (`ticket`, `cabin`, `home.dest`) + heavy missingness (`moderate` tier).
4. **Diabetes Progression** — Parquet `[442, 11]`, tabular regression (`moderate` tier).
5. **California Housing** — CSV `[20640, 9]`, medium/large tabular regression (`moderate` tier).

---

### 8. Upgraded Framework Architecture & Green AI Methodology

1. **Data Integrity & Universal Preprocessing (`carbon_automl/core/`):**
   - `DataIntegrityManager` hashes raw files before any operation and raises `DataIntegrityError` on mutation.
   - `UniversalPreprocessor` fits median/most-frequent imputers, `StandardScaler`, and `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` **strictly on the training split**, while `safe_downcast` rejects `float64 → float32` unless lossless round-trip equality holds.
2. **Evaluation & Size-Aware Optimization (`carbon_automl/evaluation/`):**
   - `ValidationEngine` isolates a 20% holdout test set (respecting `GroupShuffleSplit` or chronological `time_series` order when configured) and runs 5-fold CV on the training split only.
   - `HyperparameterOptimizer` runs Optuna TPE + `MedianPruner` using **CV scores on `X_train` only**, with equal trial budgets across tunable models (`SizeAwareOptimizer` applies controlled tuning subsets when `>= 5,000` rows).
   - `AblationAnalyzer` tests feature selection, PCA, HPO, early stopping, and leave-one-feature-out impact.
3. **Carbon Accounting & Model Intelligence (`carbon_automl/sustainability/`, `intelligence/`, `artifacts/`):**
   - Operational CO₂e = `Energy (kWh) × Carbon Intensity (0.7 kg CO₂e/kWh default)`.
   - Replaces raw CEGI with **Pareto frontier analysis** + transparent metrics (`Quality score`, `Energy/Carbon efficiency`, `Quality retention %`, `Energy/Carbon reduction %`) gated by `quality_tolerance` and `critical_class_recall_constraints`.
   - Generates **Model Carbon Passports** (JSON & offline HTML) and avoids retraining via `RetrainingManager` content-hash caching.

---

### 9. Results & Discussion (Verified Numbers & Failed Hypotheses)

#### 9.1 Original Dataset: With vs. Without MUAC
| Condition | Leakage Warnings | Recommended Model | CV `macro_f1` | Holdout `macro_f1` | Holdout Bal. Acc / ROC-AUC | Total Pipeline CO₂e (est.) |
|---|---:|---|---:|---:|---:|---:|
| **Phase 1 Legacy** | 0 (undetected) | `LightGBM + FS` | N/A | `1.0000` (w-F1) | N/A | `0.000010 kg` (train only) |
| **Upgraded (With MUAC)** | 3 (2 critical, 1 high) | `decision_tree` | `1.0000 ± 0.0000` | `1.0000` | `1.0000 / 1.0000` | `0.000617 kg` |
| **Upgraded (Without MUAC)** | 0 | `decision_tree` | `0.3150 ± 0.0213` | `0.3804` | `0.3809 / 0.5365` | `0.000532 kg` |

- **Honest Scientific Finding:** Without MUAC, the remaining 6 features achieve near-chance generalization (`ROC-AUC = 0.5365`), and `AblationAnalyzer` showed MI selection, PCA, and HPO performed **worse** than the baseline (`0.3804`). This demonstrates why automated leakage auditing is essential and why clinical viability cannot be claimed from this dataset without external validation.

#### 9.2 Cross-Dataset Generalization & When Green AI Wins
| Dataset | Format & Shape | Recommended Model | CV Score | Holdout Score | Total Energy / CO₂e (est.) |
|---|---|---|---:|---:|---|
| Malnutrition (no MUAC) | CSV `[1000, 8]` | `decision_tree` | `0.3150` (`macro_f1`) | `0.3804` | `2,738.4 J` / `0.000532 kg` |
| Breast Cancer Wisconsin | CSV `[569, 31]` | `logistic_regression_tuned` | `0.9787` (`macro_f1`) | `0.9716` (`AUC 0.9960`) | `3,048.7 J` / `0.000593 kg` |
| Titanic (no `boat/body/name`) | Parquet `[1309, 14]` | `random_forest` | `0.7850` (`macro_f1`) | `0.8015` (`AUC 0.9011`) | `4,675.2 J` / `0.000909 kg` |
| Diabetes Progression | Parquet `[442, 11]` | `ridge` | `0.4808` (`R²`) | `0.4542` (`RMSE 53.78`) | `3,679.3 J` / `0.000715 kg` |
| California Housing | CSV `[20640, 9]` | `lightgbm` | `0.8338` (`R²`) | `0.8386` (`RMSE 0.4599`) | `18,670.1 J` / `0.003630 kg` |

- **Key Takeaway:** There is no universal "one model wins all." On small datasets (`Breast Cancer`, `Diabetes`), simple linear models (`logistic_regression_tuned`, `ridge`) are both **more accurate and greener**. On larger tabular data (`California Housing`, `20,640` rows), histogram-based `lightgbm` beats `random_forest` in accuracy (`R² = 0.8338` vs. `0.7935`) while using **~13.5× less estimated training energy** (`2.502e-05` vs. `3.385e-04 kWh`).

#### 9.3 Phase 5 Synthetic Scaling Benchmark (Strictly Separated)
`SizeAwareOptimizer.run_synthetic_scale_benchmark()` (`is_synthetic=True`, LightGBM, 10 `float32` features):
- **`10,000` rows** (`moderate`, `chunk=False`): `fit=0.987s`, `pred=0.341s`, `peak_mem=3.61 MB`, `13.28 J` (est.)
- **`100,000` rows** (`heavy`, `chunk=False`): `fit=1.497s`, `pred=0.653s`, `peak_mem=8.63 MB`, `21.51 J` (est.)
- **`1,000,000` rows** (`large_scale`, `chunk_size=50,000`): `fit=12.377s`, `pred=6.713s`, `peak_mem=61.07 MB`, `190.90 J` (est.)

---

### 10. Limitations & Future Work

**Current Limitations (Disclosed Transparently):**
1. **Hardware Power Telemetry:** On Windows without RAPL/NVML counters, sub-second CodeCarbon readings carry `±50–100%` OS noise uncertainty and rely on duration-based `10 W/core` estimates as fallback.
2. **Grid Carbon Intensity:** Uses a static configurable intensity (`0.7 kg CO₂e/kWh`); `CarbonScheduler` safely returns `"unavailable"` until a live grid forecast API (e.g., Electricity Maps / WattTime) is configured.
3. **Tabular Scope:** Currently targets tabular classification and regression; deep learning / NLP workloads and `XGBoost` (`enable_xgboost: false` by default) are optional extensions.

**Planned Phase 3 Extensions:**
- Live RAPL / NVML hardware counter integration on Linux GPU servers.
- Live regional carbon-intensity API integration for `CarbonScheduler`.
- Neural tabular / deep learning compression (INT8 quantization and knowledge distillation) with the same quality-guarded Pareto accounting.

---

### 11. Conclusion

This project evolved from a dataset-specific prototype into **`carbon_automl`**, a production-grade, scientifically honest carbon-aware AutoML framework. By auditing and uncovering the `MUAC` leakage behind the preliminary `100%` score, enforcing strict training-only preprocessing and CV-only Optuna tuning, replacing opaque CEGI ratios with quality-guarded Pareto selection and statistical validation, and deploying CLI, FastAPI, Streamlit, Docker, and 104 automated pytest tests, this work demonstrates **how sustainable AI should be engineered: grounded in data integrity, statistical rigor, and transparent carbon accounting.**

---

### 12. Key Academic References & Tools

1. **Strubell, E., Ganesh, A., & McCallum, A. (2019).** "Energy and Policy Considerations for Deep Learning in NLP." *ACL 2019*. DOI: `10.18653/v1/P19-1355`
2. **Schwartz, R., et al. (2020).** "Green AI." *Communications of the ACM, 63(12)*. DOI: `10.1145/3381831`
3. **Patterson, D., et al. (2021).** "Carbon Emissions and Large Neural Network Training." *arXiv:2104.10350*
4. **Henderson, P., et al. (2020).** "Towards the Systematic Reporting of the Energy and Carbon Footprints of Machine Learning." *JMLR, 21(248)*
5. **Lacoste, A., et al. (2019).** "Quantifying the Carbon Emissions of Machine Learning." *arXiv:1910.09700*
6. **Ke, G., et al. (2017).** "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *NeurIPS 30*
7. **Akiba, T., et al. (2019).** "Optuna: A Next-generation Hyperparameter Optimization Framework." *KDD 2019*
8. **Guyon, I., & Elisseeff, A. (2003).** "An Introduction to Variable and Feature Selection." *JMLR, 3*
9. **Prechelt, L. (1998).** "Early Stopping — But When?" *Neural Networks: Tricks of the Trade*
10. **Stack:** Python 3.10, `scikit-learn`, `lightgbm`, `optuna`, `codecarbon`, `pydantic`, `fastapi`, `streamlit`, `plotly`, `matplotlib`, `scipy`, `pytest`, `Docker`.

---

## 📊 Recommended Slide Structure (18 Slides · 15 Minutes)

- **Slide 1: Title Slide** — *Carbon-Efficient Machine Learning for Sustainable Model Training (`carbon_automl`)*
- **Slide 2: Abstract & Core Research Question** (1 min) — Best predictive quality with minimal justified energy & CO₂e, without sacrificing data integrity.
- **Slide 3: Problem Statement & Motivation** (1.5 min) — Hidden compute waste vs. invalid "Green ML" claims (unmeasured noise, silent quality drops, data leakage).
- **Slide 4: Phase 0 Audit — Why Phase 1's 100% Accuracy Was Invalid** (1.5 min) — Show MUAC threshold ranges (`Severe < 11.5`, `Moderate 11.5–12.4`, `Normal >= 12.5`), Optuna test-set leakage, and raw CEGI flaw.
- **Slide 5: Research Gap & Literature Foundations** (1 min) — Integrating leakage auditing, quality gates, statistical validation, and carbon accounting in one framework.
- **Slide 6: Upgraded Architecture (`carbon_automl`)** (1.5 min) — Modular pipeline diagram: Ingestion → Profiling → Leakage → Isolated Split → Train-Only Preprocessing → CV & HPO → Carbon & Pareto Selection → Carbon Passport.
- **Slide 7: Non-Negotiable Data Integrity & Lossless Transforms** (1 min) — SHA-256 fingerprinting, `DataIntegrityError`, `safe_downcast` round-trip verification.
- **Slide 8: Leakage Detection Engine (7+ Heuristics)** (1 min) — Single-feature DecisionTree (`1.0000`), perfect range separation, MI anomaly (`97.8%`), group/temporal checks—flag, never auto-delete.
- **Slide 9: Rigorous Evaluation & Fair Optuna HPO** (1 min) — Stratified/Group/TimeSeries/Nested CV, isolated 20% holdout, calibration (`Brier`, `ECE`), controlled ablation.
- **Slide 10: Replacing CEGI — Honest Carbon Accounting & Pareto Frontier** (1.5 min) — `CO₂e = kWh × 0.7`, kWh + Joules, ±50–100% uncertainty, Bonferroni Wilcoxon tests, quality/recall tolerance enforcement.
- **Slide 11: Malnutrition Results (With vs. Without MUAC) & Ablation** (1.5 min) — Transparent reporting of collapse from `1.0000` to `0.3150` CV `macro_f1` and why ablation rejected FS/PCA/HPO on those 6 covariates.
- **Slide 12: Cross-Dataset Results (5 Public CSV/Parquet Datasets)** (1.5 min) — Linear models win on small data (`Breast Cancer 0.9787`, `Diabetes 0.4808`); `LightGBM` wins on `California Housing` (`R² 0.8338`, `13.5×` less training energy than RF).
- **Slide 13: Phase 5 Size-Aware Optimization & 10k–1M Scaling** (1 min) — Complexity tiers, chunked inference (`chunk=50,000` at 1M rows, `61.07 MB` peak RAM).
- **Slide 14: Lifecycle Intelligence — Retraining Cache & Carbon Passport** (1 min) — Content-hash reuse across renamed files; JSON/HTML Carbon Passports.
- **Slide 15: Live Interfaces Demo** (1 min) — CLI (`python main.py --config config.yaml`), FastAPI `/predict` honesty disclaimer, 12-page Streamlit dashboard, offline HTML/PDF reports.
- **Slide 16: Testing, CI & Reproducibility** (0.5 min) — **104 passing pytest tests** (`67%` coverage), GitHub Actions CI, Docker Compose.
- **Slide 17: Limitations & Future Work** (0.5 min) — Windows hardware sensor limits, experimental `CarbonScheduler`, Phase 3 roadmap.
- **Slide 18: Conclusion & Q&A** — Summary + references.

---

## 🎯 Key Talking Points (Scientifically Accurate)

- **On the Phase 0 Audit:** *"Instead of accepting a suspicious 100% accuracy from Phase 1, we audited the data and proved MUAC is a deterministic diagnostic threshold. Our framework automatically flags that leakage before training."*
- **On Honest Results:** *"When MUAC is excluded, the remaining 6 columns only achieve 0.3150 CV macro-F1—proving the original dataset cannot support clinical claims without external ground truth. Good engineering reports negative findings transparently."*
- **On Replacing CEGI:** *"Dividing accuracy by CO₂ hides poor accuracy and measurement noise. We replaced raw CEGI with quality-guarded Pareto selection, explicit ±50–100% sub-second uncertainty, and Wilcoxon significance testing."*
- **On When Green AI Truly Matters:** *"On tiny 500-row datasets, logistic regression or ridge is both more accurate and greener. On 20,640-row California Housing, LightGBM achieves higher R² (0.8338 vs. 0.7935) while consuming ~13.5× less estimated training energy than RandomForest."*

---

## 💬 Viva / Q&A Preparation

**Q: Why did Phase 1 achieve 100% accuracy, and why did it drop to ~0.315 macro-F1 when you fixed it?**  
A: In `child_health_westbengal_1000.csv`, `Mid-Upper Arm Circumference (cm)` separates `Severe` (`8.4–11.4`), `Moderate` (`11.5–12.4`), and `Normal` (`12.5–19.1`) with zero overlap—essentially encoding the target label directly. Phase 1 also tuned Optuna on the test set. Removing MUAC reveals the true signal of the remaining 6 covariates, which is near-chance (`ROC-AUC = 0.5365`). Catching this is a core scientific contribution of the upgraded framework.

**Q: Why did you replace the original CEGI (`Accuracy / CO₂`) metric?**  
A: `Accuracy / CO₂` is dimensionally incoherent (`kg⁻¹`), cannot be compared across datasets, ignores uncertainty, and can reward a broken model that consumes near-zero energy. We replaced it with raw measurements plus normalized energy/carbon efficiency, quality retention %, reduction %, and a strict quality/recall floor (`quality_tolerance = 0.005`).

**Q: How do you guarantee zero data leakage during preprocessing, feature selection, and HPO?**  
A: An isolated 20% holdout split is carved out first (using `GroupShuffleSplit` or chronological ordering when configured). `UniversalPreprocessor`, `FeatureSelector`, and `HyperparameterOptimizer` (Optuna TPE + `MedianPruner`) operate strictly inside training folds via cross-validation—the holdout test set is touched once at the very end.

**Q: How do you measure energy, and why do you report ±50–100% uncertainty on small runs?**  
A: We wrap CodeCarbon per pipeline phase (ingestion, preprocessing, CV, HPO, training, inference) and fall back to duration-based CPU estimates (`10 W/core`) when hardware RAPL/NVML counters are unavailable. Because sub-second workloads are shorter than OS sampling intervals, background-process jitter dominates; `StatisticalAnalyzer.is_demonstrably_greener()` refuses to claim savings without `p < 0.05` significance across repeated runs.

**Q: Why wouldn't you always downcast `float64` to `float32` for 50% memory savings?**  
A: Blind downcasting can silently truncate precision on sensitive measurements or IDs. `safe_downcast()` validates round-trip equality (`original == converted.astype(original.dtype)`) and rejects unsafe conversions.

**Q: How does the framework avoid unnecessary retraining?**  
A: `RetrainingManager` hashes dataset bytes (SHA-256), target/exclusions, task type, random seed, preprocessing config, and schema. Even if a CSV file is renamed or moved, an identical byte-content dataset hits the cache (`reused_cached_model = True`) without overwriting existing versioned artifacts.

**Q: Can this run on any unseen CSV or Parquet dataset without editing code?**  
A: Yes. You only update `config.yaml` (`dataset_path`, `target_column`, optional `exclude_columns`, `group_column`, `timestamp_column`) and run `python main.py --config config.yaml`. We verified this end-to-end across 5 structurally different CSV and Parquet datasets (classification and regression).

---

## 📊 Visual Aids & Live Demo Checklist

### Generated Experiment Artifacts (`experiments/charts_20261111_193047/` & `experiments/`)
- ✅ `report_20261111_193047.html` — 24-section self-contained offline research report with `MEASURED` / `ESTIMATED` / `CALCULATED` badges.
- ✅ `report_20261111_193047.pdf` — Multi-page PDF executive & technical report.
- ✅ `carbon_passport_decision_tree_20261111_193047.json` / `.html` — Model Carbon Passport.
- ✅ `model_comparison.png`, `pareto_frontier.png`, `energy_by_phase.png`, `confusion_matrix.png`, `feature_importance.png`, `ablation_results.png` (all 150 DPI).
- *(Archived Phase 1 charts remain preserved in `Phase_1/visualizations/` for historical comparison.)*

### Code Snippets Worth Showing
**1. Lossless Round-Trip Downcasting (`carbon_automl/core/preprocessing.py`):**
```python
converted = original.astype(target_dtype)
round_tripped = converted.astype(series.dtype)
if not np.array_equal(original.values, round_tripped.values):
    raise ValueError("Precision loss detected in round-trip conversion.")
```

**2. Quality-Guarded Pareto Selection (`carbon_automl/intelligence/model_selector.py`):**
```python
violations = [m["name"] for m in model_results if _quality(m) < quality_min]
# Models violating quality_min or critical_class_recall_constraints are excluded;
# falls back to baseline with explicit justification if none pass.
```

**3. Live Demo Commands:**
```bash
# Profile & detect target leakage
python main.py --config config.yaml profile

# Full training pipeline + Carbon Passport + HTML/PDF reports
python main.py --config config.yaml

# Run 104 automated pytest checks
python -m pytest tests/ -v --cov=carbon_automl

# Start FastAPI & 12-page Streamlit Dashboard
uvicorn carbon_automl.api.main:app --host 0.0.0.0 --port 8000
streamlit run carbon_automl/dashboard/app.py
```

---

## 🏆 Verified Numbers to Memorize

- **104** passing pytest tests (`67%` total statement coverage across `carbon_automl`)
- **5** real/public datasets tested (CSV & Parquet; binary, multiclass & regression)
- **7+** automated leakage heuristics (catching MUAC `1.0000` single-feature accuracy & `97.8%` MI)
- **0.7 kg CO₂e/kWh** configurable grid carbon intensity default (India)
- **0.005** (`0.5` percentage points) default quality protection tolerance
- **13.5×** lower estimated training energy for `LightGBM` vs `RandomForest` on `20,640`-row California Housing (`R² 0.8338` vs `0.7935`)
- **10k / 100k / 1M** rows verified in synthetic scaling (`61.07 MB` peak RAM & `chunk=50,000` at 1M rows)
- **12** Streamlit dashboard pages + **6** FastAPI endpoints + **7** CLI subcommands

---

**Document Version:** 3.0 (Phase 2 Upgrade)  
**Last Updated:** November 12, 2026  
**Repository:** `https://github.com/aninda8680/Carbon-Emission.git` (latest upgrade commit `f23f877`)
