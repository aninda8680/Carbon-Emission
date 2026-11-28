# Carbon-Aware AutoML (`carbon-automl`) — Complete Beginner's Guide

Welcome! If you have never seen this project before, this guide explains **what it does**, **how it works**, **every command you can run**, and **what the real outputs look like**—all in plain, simple English.

---

## 1. What Is This Project? (Explained Simply)

Imagine you need to deliver a letter down the street:
- A **normal AutoML tool** ("Naive pipeline") tests **every vehicle in the garage**—a bicycle, a scooter, a sedan, a sports car, and a giant truck—and spends a lot of time tuning every engine just to pick the fastest one. That wastes fuel, time, and electricity (which creates $\text{CO}_2$ emissions).
- **Carbon-Aware AutoML** ("Green pipeline") is smarter:
  1. **Checks the data for "cheating clues" first** (*Data Leakage Detection*), so you don't fool yourself with fake 100% accuracy.
  2. **Tests small, low-energy models first** (like a Decision Tree) before touching heavy models (like Random Forest or LightGBM). If a small model already hits your accuracy target, it **skips the heavy models and skips expensive tuning** (*Cheap-First Evaluation*).
  3. **Uses early stopping and feature selection** so models don't train longer or on more columns than needed.
  4. **Measures electricity (kWh) and carbon pollution (kg $\text{CO}_2\text{e}$)** for every single step and prints a **Carbon Passport** (like a nutrition label for an AI model).
  5. **Proves the savings statistically** using a head-to-head race (`green-proof`) comparing the Naive pipeline against the Green pipeline.

In our actual run on the sample dataset (`child_health_westbengal_1000.csv`):
- **Accuracy stayed identical** (`1.0000` vs `1.0000` Macro F1)
- **Energy dropped by 88.9%** (`0.000219 kWh` → `0.0000244 kWh`)
- **Carbon emissions ($\text{CO}_2\text{e}$) dropped by 88.9%**
- **Time dropped by 85.5%** (`52.92 seconds` → `7.66 seconds`)

---

## 2. Project Map (What Each Folder & File Does)

| File / Folder | What It Is (Plain English) |
|---|---|
| `main.py` | The main command-line program you run to profile data, train models, run benchmarks, or make predictions. |
| `config.yaml` | The settings file (which CSV dataset to use, which column to predict, carbon intensity, green switches). |
| `config_green_proof_*.yaml` | Ready-made extra configs (e.g., auto-excluding leaky columns, or 10,000-row classification/regression datasets). |
| `datasets/` | Sample CSV data files: `child_health_westbengal_1000.csv`, `sklearn_make_classification_10000.csv`, `sklearn_make_regression_10000.csv`. |
| `carbon_automl/` | The Python package containing all core logic: data profiling, leakage checks, model zoo, energy tracking, Pareto selection, reporting, API, and dashboard. |
| `experiments/` | Output folder where every run saves JSON results, HTML & PDF reports, PNG charts, and Carbon Passports. |
| `models/` | Output folder where trained AI models (`.joblib` files) and the model registry live. |
| `tests/` | 113 automated tests (`pytest`) to verify everything works properly. |
| `Dockerfile` & `docker-compose.yml` | Runs the FastAPI backend (`:8000`) and Streamlit visual dashboard (`:8501`) inside Docker containers. |
| `green_proof_console_log.md` | The full, uncut terminal log from running the 10-repeat `green-proof` benchmark in Docker. |

---

## 3. How to Start the Project

You can run this project in **two ways**: **Docker** (easiest, recommended) or **Local Python**.

### Option A: Using Docker (Easiest)

1. Build and start both the API server and the web dashboard:
   ```powershell
   docker compose up --build
   ```
   *(Add `-d` if you want it to run in the background: `docker compose up -d --build`.)*

2. Check that both containers are running:
   ```powershell
   docker compose ps
   ```
   **Actual output:**
   ```text
   NAME                      IMAGE                       COMMAND                  SERVICE     CREATED       STATUS       PORTS
   carbon-automl-api         carbon-emission-api         "uvicorn carbon_auto…"   api         3 hours ago   Up 3 hours   0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
   carbon-automl-dashboard   carbon-emission-dashboard   "streamlit run carbo…"   dashboard   3 hours ago   Up 3 hours   0.0.0.0:8501->8501/tcp, [::]:8501->8501/tcp
   ```

3. Open in your browser:
   - **Interactive Visual Dashboard (Streamlit):** `http://localhost:8501`
     - Includes 12 pages: *Overview*, *Dataset Profiling*, *Data Integrity*, *Leakage Analysis*, *Model Benchmarking*, *Energy & Carbon Analysis*, *Pareto Frontier*, *Carbon Budget*, *Carbon Passport*, *Model Registry*, *Predictions*, and *Experiment History*.
   - **REST API Interactive Docs (Swagger UI):** `http://localhost:8000/docs`

> **Tip:** When using Docker, run any `main.py` command inside the `api` container like this:
> ```powershell
> docker compose exec api python main.py <subcommand>
> ```
> *(Use `-T` after `exec` if you are piping or saving logs in a script: `docker compose exec -T api ...`)*

---

### Option B: Running Locally Without Docker (Python 3.10+)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# Optional: install dev/test tools (pytest, httpx)
pip install -e ".[dev]"
```

Then start the API and Dashboard in separate terminals:
```powershell
# Terminal 1: FastAPI backend (http://localhost:8000)
uvicorn carbon_automl.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit dashboard (http://localhost:8501)
streamlit run carbon_automl/dashboard/app.py --server.port=8501 --server.address=0.0.0.0
```

When running locally, replace `docker compose exec api python main.py ...` in the commands below with just `python main.py ...`.

---

## 4. Every Command Explained (With Real Outputs)

### Step 0: See All Available Commands (`--help`)

**Command:**
```powershell
docker compose exec -T api python main.py --help
```

**Actual output:**
```text
usage: carbon-automl [-h] [--config CONFIG]
                     [--log-level {DEBUG,INFO,WARNING,ERROR}]
                     {profile,train,benchmark,green-proof,report,predict,compare,validate}
                     ...

Carbon-Aware AutoML Framework

positional arguments:
  {profile,train,benchmark,green-proof,report,predict,compare,validate}
    profile             Profile dataset and report leakage warnings
    train               Run full training pipeline
    benchmark           Repeated-CV training for statistical comparison
    green-proof         Naive vs Green pipeline comparison benchmark
    report              Generate HTML report from experiment results
    predict             Run predictions with a saved model
    compare             Compare two experiment result files
    validate            Validate config + dataset without training

options:
  -h, --help            show this help message and exit
  --config CONFIG, -c CONFIG
                        Path to YAML configuration file (default: config.yaml)
  --log-level {DEBUG,INFO,WARNING,ERROR}
                        Logging verbosity
```

---

### Step 1: Check That Your Config & Dataset Are Valid (`validate`)

Think of this as a pre-flight safety check before training anything. It checks that `config.yaml` has valid settings and that the CSV file exists and loads cleanly.

**Command:**
```powershell
docker compose exec -T api python main.py validate
```

**Actual output:**
```text
19:57:44 [INFO] carbon_automl: Configuration loaded and validated from config.yaml

========================================================================
  CONFIGURATION & DATASET VALIDATION
========================================================================
  Config path         : config.yaml
  Dataset path        : datasets/child_health_westbengal_1000.csv
  Target column       : Malnutrition Status
  Task type           : auto
  Validation strategy : stratified_kfold
  Carbon intensity    : 0.7 kg CO2e/kWh
  [OK] Dataset exists : /app/datasets/child_health_westbengal_1000.csv
  [OK] Dataset loaded : shape=(1000, 8), sha256=c68a778e13cc257f...

  ✓ Validation passed.
```

*(You can also run `python main.py validate --print-defaults` to see every default config option.)*

---

### Step 2: Inspect the Data & Catch "Cheating" Columns (`profile`)

Before training an AI model, this command examines every column, checks for missing values, and runs **Data Leakage Detection**.

**What is Data Leakage?** Suppose you want to predict if a child has malnutrition, and one of your input columns is `Mid-Upper Arm Circumference (cm)` (MUAC)—which is literally the WHO medical rule used to define the answer! If you leave it in, the AI gets 100% by memorizing one cutoff rule instead of learning real health patterns. This tool catches that automatically!

**Command:**
```powershell
docker compose exec -T api python main.py profile
```

**Actual output:**
```text
========================================================================
  DATASET PROFILING
========================================================================
19:57:48 [INFO] carbon_automl: Configuration loaded and validated from config.yaml
  Dataset : /app/datasets/child_health_westbengal_1000.csv
  Shape   : (1000, 8) (features=(1000, 7))
  SHA-256 : c68a778e13cc257f80f9edb8c44ea2b42eb9c30fcbbcbb9cce3d4c4bbb1d7ca8
  Task    : classification
  Memory  : 0.2147 MB
  Dup rows: 0

  Feature types:
    Age (months)                             numerical                    missing=0
    Gender                                   binary                       missing=0
    Height (cm)                              numerical                    missing=0
    Weight (kg)                              numerical                    missing=0
    Subdivision (West Bengal)                categorical                  missing=0
    Mother's Education                       categorical                  missing=0
    Mid-Upper Arm Circumference (cm)         numerical                    missing=0

========================================================================
  LEAKAGE ANALYSIS
========================================================================

  [CRITICAL LEAKAGE] Feature: Mid-Upper Arm Circumference (cm)
    Method : single_feature_performance
    Evidence: Mid-Upper Arm Circumference (cm) achieves 1.0000 accuracy alone using DecisionTree(max_depth=3) (DummyClassifier baseline: 0.6550).
    Action  : Verify whether 'Mid-Upper Arm Circumference (cm)' is a post-outcome measurement, diagnostic criterion, or direct proxy for the target; consider adding it to exclude_columns.

  [CRITICAL LEAKAGE] Feature: Mid-Upper Arm Circumference (cm)
    Method : perfect_range_separation
    Evidence: Feature 'Mid-Upper Arm Circumference (cm)' has completely non-overlapping value ranges per class (Severe: [8.4, 11.4], Moderate: [11.5, 12.4], Normal: [12.5, 19.1]).
    Action  : 'Mid-Upper Arm Circumference (cm)' deterministically separates target classes and is almost certainly a diagnostic rule or target proxy; exclude it unless intentionally evaluating a rule-based baseline.

  [HIGH LEAKAGE] Feature: Mid-Upper Arm Circumference (cm)
    Method : mutual_information_anomaly
    Evidence: Feature 'Mid-Upper Arm Circumference (cm)' accounts for 97.8% of total mutual information across features (MI=0.8767 of total 0.8962).

  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  CRITICAL TARGET LEAKAGE DETECTED!
  The feature(s) above deterministically or near-deterministically
  predict the target. Results obtained with them included do NOT
  reflect generalisable predictive performance.
  To exclude them, add their names to `exclude_columns` in config.yaml.
  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
```

> **Note:** If you want the pipeline to automatically remove leaky columns instead of just warning you, set `leakage_on_critical_action: "auto_exclude"` in `config.yaml` (or use `config_green_proof_default_auto_exclude.yaml`).

---

### Step 3: Train the AI Model (`train`)

This runs the full 12-step Green AutoML pipeline:
1. Loads & fingerprints the dataset (SHA-256)
2. Profiles task type (`classification`) and dataset tier (`light`)
3. Checks for data leakage
4. Splits data cleanly into **800 training rows** and **200 untouched holdout test rows**
5. Preprocesses data (fitted *only* on training rows so test data never leaks) & selects top features by Mutual Information (`7 -> 4 features`)
6. Evaluates **cheap models first** (`dummy`, `logistic_regression`, `decision_tree`)
7. Sees `decision_tree` already scored `1.0000` (above the `0.9950` quality floor), so it **skips** `random_forest`, `extra_trees`, `lightgbm`, and skips Optuna hyperparameter tuning!
8. Evaluates on the 200-row holdout test set, runs ablation analysis, and saves the model, Carbon Passport, JSON, HTML report, PDF report, and PNG charts.

**Command:**
```powershell
docker compose exec -T api python main.py train --force-retrain
```
*(Without `--force-retrain`, if you already trained on the exact same dataset + config, it smartly reuses the cached model to save 100% of training energy!)*

**Actual output:**
```text
19:58:04 [INFO] carbon_automl: Configuration loaded and validated from config.yaml

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
========================================================================
  [CRITICAL LEAKAGE] Feature: Mid-Upper Arm Circumference (cm) ...

========================================================================
  Step 3b · Retraining Cache Check
========================================================================
  Experiment hash: c8ea14869ec1a909...

========================================================================
  Step 4 · Isolated Train / Holdout-Test Split
========================================================================
  Train split: 800 rows | Isolated Holdout Test split: 200 rows

========================================================================
  Step 5 · Preprocessing (Fit on Train Only)
========================================================================
  Transformed shape: train=(800, 7), test=(200, 7)

========================================================================
  Step 5b · Feature Selection (Train Split Only, Task 2)
========================================================================
  Task 2 Feature Selection: 7 → 4 features (3 dropped). Top 5 by MI: ['Mid-Upper Arm Circumference (cm)', 'Weight (kg)', 'Gender', 'Height (cm)', "Mother's Education"]

========================================================================
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=9.552e-07 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=1.734e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=1.068e-06 kWh

  [Task 4 cheap-first] Best cheap model macro_f1=1.0000 meets quality floor (0.9950 - margin 0.0200). Skipping 3 heavy model(s) to avoid unnecessary compute.
  [SKIP cheap-first] random_forest          — cheap model already meets quality floor (score=1.0000). Estimated avoided energy: 4.17e-06 kWh (10 W × assumed 1.5 s; not measured).
  [SKIP cheap-first] extra_trees            — cheap model already meets quality floor (score=1.0000). Estimated avoided energy: 4.17e-06 kWh (10 W × assumed 1.5 s; not measured).
  [SKIP cheap-first] lightgbm               — cheap model already meets quality floor (score=1.0000). Estimated avoided energy: 4.17e-06 kWh (10 W × assumed 1.5 s; not measured).

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  [Task 4 cheap-first] Cheap model met quality floor — skipping Optuna HPO to save energy.

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 3
  Pareto-optimal models: ['dummy', 'decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000001 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v64.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_195812.json
  Registered model_id: b3bfe240-8522-4e5d-8caf-13fc35e6b9b7
  Experiment JSON -> /app/experiments/experiment_20261128_195812.json
  HTML report     -> /app/experiments/report_20261128_195812.html
  PDF report      -> /app/experiments/report_20261128_195812.pdf
  Charts          -> /app/experiments/charts_20261128_195812

========================================================================
  TRAINING SUMMARY
========================================================================
  Recommended model : decision_tree
  CV Score          : 1.0
  Total CO2e        : 8.112391303496094e-06 kg
  Model ID          : b3bfe240-8522-4e5d-8caf-13fc35e6b9b7
```

---

### Step 4: The "Green-Proof" Head-to-Head Benchmark (`green-proof`)

This is the main scientific proof command of the project. It runs **10 paired repeats** (`N = 10`) on the exact same machine and dataset:
- **Naive Pipeline**: Trains *all* models (`dummy`, `logistic_regression`, `decision_tree`, `random_forest`, `extra_trees`, `lightgbm`), runs Optuna hyperparameter tuning on every model, and turns off green shortcuts (`11` model evaluations per run).
- **Green Pipeline**: Enables Feature Selection, Early Stopping, and Cheap-First Evaluation (`3` model evaluations per run).

**Command:**
```powershell
docker compose exec -T api python main.py green-proof
```
*(You can run fewer repeats for a quick test with `--n-repeats 3`.)*

**Actual Final Output Table (from [green_proof_console_log.md](file:///d:/MYSELF/GRP/Carbon-Emission/green_proof_console_log.md)):**
```text
========================================================================
  GREEN-PROOF BENCHMARK RESULTS
========================================================================
  Metric                    Naive Pipeline (Mean ± Std)    Green Pipeline (Mean ± Std)    Delta / Savings     
  ---------------------------------------------------------------------------------------------------------
  Test macro_f1             1.0000 ± 0.0000                1.0000 ± 0.0000                +0.0000             
  Total Energy (kWh)        2.192e-04 ± 4.300e-05          2.440e-05 ± 5.245e-06          +88.9%              
  Total CO2e (kg)           1.535e-04 ± 3.010e-05          1.708e-05 ± 3.672e-06          +88.9%              
  Pipeline Time (s)         52.92 ± 9.26                   7.66 ± 1.65                    +85.5%              
  Models Evaluated          11.0                           3.0                            -8.0 models         
  ---------------------------------------------------------------------------------------------------------
  Statistical Significance: Paired Wilcoxon energy test: p=0.001953; N=10. Statistically significant difference.

  [HONEST REPORTING] Green pipeline reduced energy by 88.9% and CO2e by 88.9%.
  Proof JSON saved -> /app/experiments/green_proof_20261128_184450.json
  Proof Chart saved -> /app/experiments/green_proof_20261128_184450.png
  Proof HTML Report saved -> /app/experiments/green_proof_report_20261128_184450.html
```

#### Why Did the Green Pipeline Save 88.9% Energy?
Looking inside [green_proof_20261128_184450.json](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_20261128_184450.json), here is where the **Naive Pipeline** burned most of its time and energy per run:
- `hpo_random_forest` (Optuna tuning Random Forest): **19.86 s**, `8.01e-05 kWh`
- `hpo_extra_trees` (Optuna tuning Extra Trees): **5.19 s**, `2.10e-05 kWh`
- `cv_tuned_random_forest`: **3.59 s**, `1.45e-05 kWh`
- `hpo_logistic_regression`: **3.01 s**, `1.71e-05 kWh`
- `train_random_forest_rep1` + `hpo_lightgbm` + `cv_tuned_extra_trees` + etc.

Meanwhile, the **Green Pipeline** noticed `decision_tree` hit `1.0000` in **< 1 second**, skipped all heavy models and Optuna HPO, and finished with **zero drop in accuracy** (`p = 0.001953 < 0.05`, Wilcoxon effect size `r = 0.979`).

**Files produced by this run:**
- Full terminal log: [green_proof_console_log.md](file:///d:/MYSELF/GRP/Carbon-Emission/green_proof_console_log.md)
- Raw numbers & statistics: [green_proof_20261128_184450.json](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_20261128_184450.json)
- Visual 4-panel bar chart: [green_proof_20261128_184450.png](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_20261128_184450.png)
- Interactive HTML report: [green_proof_report_20261128_184450.html](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/green_proof_report_20261128_184450.html)

---

### Step 5: Use a Trained Model to Predict New Data (`predict`)

Take the `model_id` printed at the end of `train` (e.g., `b3bfe240-8522-4e5d-8caf-13fc35e6b9b7`) and predict on any CSV file.

**Command:**
```powershell
docker compose exec -T api python main.py predict --model-id b3bfe240-8522-4e5d-8caf-13fc35e6b9b7 --input datasets/child_health_westbengal_1000.csv --output /tmp/sample_preds.csv
docker compose exec -T api head -n 6 /tmp/sample_preds.csv
```

**Actual output:**
```text
19:58:35 [INFO] carbon_automl: Configuration loaded and validated from config.yaml

========================================================================
  PREDICTION
========================================================================
  Predictions (1000 rows) saved -> /tmp/sample_preds.csv
Age (months),Gender,Height (cm),Weight (kg),Subdivision (West Bengal),Mother's Education,Mid-Upper Arm Circumference (cm),Malnutrition Status,prediction
44,Female,95.6,15.5,Nadia,Secondary,13.0,Normal,Normal
57,Male,83.8,6.8,Malda,Secondary,11.8,Moderate,Moderate
34,Female,85.0,12.6,Malda,Illiterate,11.9,Moderate,Moderate
20,Male,88.3,14.3,Kolkata,Illiterate,11.8,Moderate,Moderate
48,Male,86.3,13.1,South 24 Parganas,Secondary,11.5,Moderate,Moderate
```

---

### Step 6: Other Useful CLI Commands (`benchmark`, `report`, `compare`)

| Goal | Command |
|---|---|
| Run repeated Cross-Validation benchmark | `docker compose exec -T api python main.py benchmark` |
| Generate an HTML report from any saved experiment JSON | `docker compose exec -T api python main.py report -e experiments/experiment_20261128_195812.json -o experiments/custom_report.html` |
| Compare two experiment JSON files side by side | `docker compose exec -T api python main.py compare experiments/<exp_a>.json experiments/<exp_b>.json` |

---

### Step 7: Try Other Datasets & Configs (`--config`)

The project includes 3 extra pre-configured YAML files you can pass with `--config`:

1. **Auto-exclude leaky MUAC column** (so the model must learn from Age, Height, Weight, Gender, Subdivision, Mother's Education instead of cheating):
   ```powershell
   docker compose exec -T api python main.py --config config_green_proof_default_auto_exclude.yaml green-proof
   ```
2. **10,000-row Classification dataset** (`datasets/sklearn_make_classification_10000.csv`):
   ```powershell
   docker compose exec -T api python main.py --config config_green_proof_classification_10000.yaml green-proof
   ```
3. **10,000-row Regression dataset** (`datasets/sklearn_make_regression_10000.csv`):
   ```powershell
   docker compose exec -T api python main.py --config config_green_proof_regression_10000.yaml green-proof
   ```

---

## 5. Using the REST API (`http://localhost:8000`)

The FastAPI server exposes 6 endpoints (defined in [carbon_automl/api/main.py](file:///d:/MYSELF/GRP/Carbon-Emission/carbon_automl/api/main.py)):

| Method & Path | What It Does |
|---|---|
| `GET /health` | Checks if the API is alive and returns the framework version. |
| `GET /models` | Lists all trained & registered models with their metrics and Carbon Passport paths. |
| `GET /models/{model_id}` | Gets full metadata and metrics for one specific model. |
| `GET /carbon-report/{model_id}` | Returns the Carbon Passport JSON for that model. |
| `POST /predict` | Sends feature values in JSON and gets back the prediction + inference energy estimate. |
| `POST /benchmark` | Starts an asynchronous AutoML benchmark run in the background. |

**Example 1 — Health check (PowerShell):**
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" | ConvertTo-Json
```
**Actual output:**
```json
{
    "status": "ok",
    "version": "1.0.0",
    "timestamp": "2026-11-28T19:58:15.344763+00:00"
}
```

**Example 2 — List registered models:**
```powershell
(Invoke-RestMethod -Uri "http://localhost:8000/models") | Select-Object -First 2 | ConvertTo-Json -Depth 4
```
**Actual output (abbreviated to first entry):**
```json
[
    {
        "registry_id": "2efcd03e-7673-4965-8445-7a01d6e61f44",
        "model_name": "decision_tree",
        "artifact_path": "D:\\MYSELF\\GRP\\Carbon-Emission\\models\\decision_tree_c8ea14869ec1.joblib",
        "metrics": {
            "accuracy": 1.0,
            "macro_f1": 1.0,
            "weighted_f1": 1.0,
            "balanced_accuracy": 1.0,
            "roc_auc_ovr": 1.0,
            "cv_score": 1.0
        },
        "carbon_passport_path": "D:\\MYSELF\\GRP\\Carbon-Emission\\experiments\\carbon_passport_decision_tree_20261111_193047.json",
        "experiment_hash": "c8ea14869ec1a9097b1cdd28b2259d7e2507e19fcd448085a467484774af0f9c",
        "registered_at": "2026-11-11T19:30:47.428043+00:00"
    }
]
```

---

## 6. What Is Inside a "Carbon Passport"?

Every winning model gets a JSON "Carbon Passport" saved in `experiments/`. From [carbon_passport_decision_tree_20261128_184445.json](file:///d:/MYSELF/GRP/Carbon-Emission/experiments/carbon_passport_decision_tree_20261128_184445.json), it records:

- **Model & Dataset Identity**: `decision_tree`, SHA-256 dataset hash (`c68a778e13cc...`), 1,000 rows × 8 columns, exact column names & types.
- **Hardware Snapshot**: `16` CPU cores, `11.53 GB` RAM, Python `3.10.22`, scikit-learn `1.7.2`.
- **Training Cost**: `0.3835 s` duration, `1.548e-06 kWh` energy, `1.084e-06 kg CO2e` (using `0.7 kg CO2e/kWh` for India's grid average, with a note on regional variance).
- **Inference Cost**: `5.245e-09 kWh` per 1,000 predictions, `0.534 ms` median latency (`p50_ms`).
- **Quality Scores**: `accuracy: 1.0`, `macro_f1: 1.0`, `balanced_accuracy: 1.0`, confusion matrix.

---

## 7. Running the Automated Tests (`pytest`)

> **Important:** The `tests/` folder is on your local machine (not copied into the Docker image), so run `pytest` directly from your project root in PowerShell/terminal:

```powershell
# Run all 113 tests
pytest

# Or skip slow tests (>10 seconds each)
pytest -m "not slow"
```

When verified locally (`pytest --collect-only -q`), the test suite collects **113 tests** across ingestion, profiling, preprocessing, leakage detection, carbon calculation, evaluation, quality constraints, model registry, reporting, CLI, API, dashboard, and green pipeline behavior.

---

## 8. Quick Troubleshooting

- **`docker compose exec` fails with "container is not running"**: Run `docker compose up -d` first.
- **Want to re-run training from scratch instead of using cache**: Add `--force-retrain` (`python main.py train --force-retrain`).
- **Want to change the dataset or target column**: Edit `dataset_path` and `target_column` in [config.yaml](file:///d:/MYSELF/GRP/Carbon-Emission/config.yaml), then run `python main.py validate` to verify before training.
