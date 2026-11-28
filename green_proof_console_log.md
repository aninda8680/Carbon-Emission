# Green-Proof Console Log

- **Command**: `docker compose exec -T api python main.py green-proof`
- **Timestamp**: 2026-11-29 00:02–00:14 IST (container UTC: 2026-11-28 18:32–18:44)
- **Generated Artifacts**:
  - `experiments/green_proof_20261128_184450.json`
  - `experiments/green_proof_20261128_184450.png`
  - `experiments/green_proof_report_20261128_184450.html`

## Full Console Output

```text
Command exited with code 1.

Command output:

========================================================================
  GREEN-PROOF BENCHMARK (Naive vs Green Pipeline)
========================================================================
  Comparing Naive vs Green pipeline across 10 repeated run(s)...


======================================================================
  BENCHMARK REPEAT 1/10 — NAIVE PIPELINE
======================================================================
docker : 18:32:12 [INFO] carbon_automl: Configuration loaded and validated from config.yaml
At line:1 char:122
+ ... } catch {}; docker compose exec -T api python main.py green-proof 2>& ...
+                 ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (18:32:12 [INFO]...rom config.yaml:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
 

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
[codecarbon INFO @ 18:32:14] offline tracker init
[codecarbon WARNING @ 18:32:14] Multiple instances of codecarbon are allowed to run at the same time.
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=9.946e-07 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=2.179e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=1.091e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=4.712e-06 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=3.615e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=1.998e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['dummy', 'decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000001 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v47.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183243.json
  Registered model_id: 28f49c06-cb81-49bb-a56e-115a59bcde38
  Experiment JSON -> /app/experiments/experiment_20261128_183243.json
  HTML report     -> /app/experiments/report_20261128_183243.html
  PDF report      -> /app/experiments/report_20261128_183243.pdf
  Charts          -> /app/experiments/charts_20261128_183243

======================================================================
  BENCHMARK REPEAT 1/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=9.045e-07 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=1.745e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=9.254e-07 kWh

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
18:32:49 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v48.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183250.json
  Registered model_id: 330ba4a4-5f81-4ba8-ac7e-005063918cd4
  Experiment JSON -> /app/experiments/experiment_20261128_183250.json
  HTML report     -> /app/experiments/report_20261128_183250.html
  PDF report      -> /app/experiments/report_20261128_183250.pdf
  Charts          -> /app/experiments/charts_20261128_183250

======================================================================
  BENCHMARK REPEAT 2/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=9.907e-07 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=4.964e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.620e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=9.845e-06 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=8.446e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=4.268e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['dummy', 'decision_tree_tuned']
  Recommended : decision_tree_tuned
  Justification: 'decision_tree_tuned' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000002 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_tuned_c8ea14869ec1_v28.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_tuned_20261128_183353.json
  Registered model_id: cade8e73-2d5d-432a-9467-e76dcfc71571
  Experiment JSON -> /app/experiments/experiment_20261128_183353.json
  HTML report     -> /app/experiments/report_20261128_183353.html
  PDF report      -> /app/experiments/report_20261128_183353.pdf
  Charts          -> /app/experiments/charts_20261128_183353

======================================================================
  BENCHMARK REPEAT 2/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.792e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=3.215e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.930e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:34:08 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v49.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183410.json
  Registered model_id: cc007963-99ed-48a8-bca0-7d5edd4c1f30
  Experiment JSON -> /app/experiments/experiment_20261128_183410.json
  HTML report     -> /app/experiments/report_20261128_183410.html
  PDF report      -> /app/experiments/report_20261128_183410.pdf
  Charts          -> /app/experiments/charts_20261128_183410

======================================================================
  BENCHMARK REPEAT 3/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.667e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=4.675e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.894e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.067e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=9.717e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=4.289e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['lightgbm_tuned']
  Recommended : lightgbm_tuned
  Justification: 'lightgbm_tuned' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000002 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/lightgbm_tuned_c8ea14869ec1_v2.joblib
  Carbon Passport -> /app/experiments/carbon_passport_lightgbm_tuned_20261128_183517.json
  Registered model_id: 8c3a6097-ce93-45ef-99cb-fce9b36e3edc
  Experiment JSON -> /app/experiments/experiment_20261128_183517.json
  HTML report     -> /app/experiments/report_20261128_183517.html
  PDF report      -> /app/experiments/report_20261128_183517.pdf
  Charts          -> /app/experiments/charts_20261128_183517

======================================================================
  BENCHMARK REPEAT 3/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.690e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=2.977e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.826e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:35:30 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v50.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183533.json
  Registered model_id: 239fd846-b9b3-4441-92a0-ee44d8c6e4ad
  Experiment JSON -> /app/experiments/experiment_20261128_183533.json
  HTML report     -> /app/experiments/report_20261128_183533.html
  PDF report      -> /app/experiments/report_20261128_183533.pdf
  Charts          -> /app/experiments/charts_20261128_183533

======================================================================
  BENCHMARK REPEAT 4/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.738e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=6.756e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.758e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.069e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=7.739e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=4.611e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['dummy', 'decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v51.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183632.json
  Registered model_id: 5f5d8d5a-6e82-41b1-9d48-8eb6832df890
  Experiment JSON -> /app/experiments/experiment_20261128_183632.json
  HTML report     -> /app/experiments/report_20261128_183632.html
  PDF report      -> /app/experiments/report_20261128_183632.pdf
  Charts          -> /app/experiments/charts_20261128_183632

======================================================================
  BENCHMARK REPEAT 4/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.713e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=3.093e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.757e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:36:45 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v52.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183648.json
  Registered model_id: bd067fe9-328c-4541-83af-0a8c97861d12
  Experiment JSON -> /app/experiments/experiment_20261128_183648.json
  HTML report     -> /app/experiments/report_20261128_183648.html
  PDF report      -> /app/experiments/report_20261128_183648.pdf
  Charts          -> /app/experiments/charts_20261128_183648

======================================================================
  BENCHMARK REPEAT 5/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.607e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=5.092e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.669e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.090e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=9.474e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=4.381e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['dummy', 'decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v53.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183749.json
  Registered model_id: 470b63ef-ecc1-4e79-8570-462da7e70cdb
  Experiment JSON -> /app/experiments/experiment_20261128_183749.json
  HTML report     -> /app/experiments/report_20261128_183749.html
  PDF report      -> /app/experiments/report_20261128_183749.pdf
  Charts          -> /app/experiments/charts_20261128_183749

======================================================================
  BENCHMARK REPEAT 5/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.583e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=3.069e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.704e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:38:02 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v54.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183805.json
  Registered model_id: 0a2dde1f-36c9-49df-a922-2635df557430
  Experiment JSON -> /app/experiments/experiment_20261128_183805.json
  HTML report     -> /app/experiments/report_20261128_183805.html
  PDF report      -> /app/experiments/report_20261128_183805.pdf
  Charts          -> /app/experiments/charts_20261128_183805

======================================================================
  BENCHMARK REPEAT 6/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.774e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=1.372e-05 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.700e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.079e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=8.652e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=3.753e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v55.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183910.json
  Registered model_id: e71cda1b-3b1c-4383-80b0-a0bee1cc7302
  Experiment JSON -> /app/experiments/experiment_20261128_183910.json
  HTML report     -> /app/experiments/report_20261128_183910.html
  PDF report      -> /app/experiments/report_20261128_183910.pdf
  Charts          -> /app/experiments/charts_20261128_183910

======================================================================
  BENCHMARK REPEAT 6/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.753e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=3.639e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.704e-06 kWh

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
  Pareto-optimal models: ['decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:39:24 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v56.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_183926.json
  Registered model_id: 6992a5e0-0fd6-4000-bb43-a5a43ab11220
  Experiment JSON -> /app/experiments/experiment_20261128_183926.json
  HTML report     -> /app/experiments/report_20261128_183926.html
  PDF report      -> /app/experiments/report_20261128_183926.pdf
  Charts          -> /app/experiments/charts_20261128_183926

======================================================================
  BENCHMARK REPEAT 7/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.650e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=1.194e-05 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.738e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.084e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=9.439e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=4.536e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['dummy', 'decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v57.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184030.json
  Registered model_id: e913c6df-3e2c-40b7-bf04-c95441429456
  Experiment JSON -> /app/experiments/experiment_20261128_184030.json
  HTML report     -> /app/experiments/report_20261128_184030.html
  PDF report      -> /app/experiments/report_20261128_184030.pdf
  Charts          -> /app/experiments/charts_20261128_184030

======================================================================
  BENCHMARK REPEAT 7/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.640e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=3.438e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.752e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:40:43 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v58.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184045.json
  Registered model_id: 9ce5eebe-8518-4fbf-9d97-8a17813f9125
  Experiment JSON -> /app/experiments/experiment_20261128_184045.json
  HTML report     -> /app/experiments/report_20261128_184045.html
  PDF report      -> /app/experiments/report_20261128_184045.pdf
  Charts          -> /app/experiments/charts_20261128_184045

======================================================================
  BENCHMARK REPEAT 8/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.713e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=9.063e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.716e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.099e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=9.363e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=3.605e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['dummy', 'decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v59.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184151.json
  Registered model_id: 2337dc25-d30f-4743-8e5b-86aa42f1fb6c
  Experiment JSON -> /app/experiments/experiment_20261128_184151.json
  HTML report     -> /app/experiments/report_20261128_184151.html
  PDF report      -> /app/experiments/report_20261128_184151.pdf
  Charts          -> /app/experiments/charts_20261128_184151

======================================================================
  BENCHMARK REPEAT 8/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.842e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=2.937e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.871e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:42:05 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v60.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184207.json
  Registered model_id: 9df869e4-08aa-4134-ab53-9b8b405ea24c
  Experiment JSON -> /app/experiments/experiment_20261128_184207.json
  HTML report     -> /app/experiments/report_20261128_184207.html
  PDF report      -> /app/experiments/report_20261128_184207.pdf
  Charts          -> /app/experiments/charts_20261128_184207

======================================================================
  BENCHMARK REPEAT 9/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=4.375e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=2.134e-05 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=5.190e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.677e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=1.367e-05 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=6.699e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['decision_tree_tuned']
  Recommended : decision_tree_tuned
  Justification: 'decision_tree_tuned' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_tuned_c8ea14869ec1_v29.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_tuned_20261128_184315.json
  Registered model_id: e1fd4dbc-97a8-40dd-826e-61f130c701f9
  Experiment JSON -> /app/experiments/experiment_20261128_184315.json
  HTML report     -> /app/experiments/report_20261128_184315.html
  PDF report      -> /app/experiments/report_20261128_184315.pdf
  Charts          -> /app/experiments/charts_20261128_184315

======================================================================
  BENCHMARK REPEAT 9/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.743e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=2.841e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.770e-06 kWh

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
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000003 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:43:29 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v61.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184332.json
  Registered model_id: 1a149417-c569-4acd-a136-abe9bc50aae8
  Experiment JSON -> /app/experiments/experiment_20261128_184332.json
  HTML report     -> /app/experiments/report_20261128_184332.html
  PDF report      -> /app/experiments/report_20261128_184332.pdf
  Charts          -> /app/experiments/charts_20261128_184332

======================================================================
  BENCHMARK REPEAT 10/10 — NAIVE PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  Step 7 · Model Zoo Cross-Validation
========================================================================
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.775e-06 kWh
  logistic_regression    macro_f1=0.9625 ± 0.0098 | energy=6.891e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=2.423e-06 kWh
  random_forest          macro_f1=1.0000 ± 0.0000 | energy=1.002e-05 kWh
  extra_trees            macro_f1=0.9122 ± 0.0240 | energy=8.971e-06 kWh
  lightgbm               macro_f1=1.0000 ± 0.0000 | energy=4.360e-06 kWh

========================================================================
  Step 8 · Hyperparameter Optimisation (Fair Trial Budget)
========================================================================
  Allocating 6 trials to each of 5 tunable models.
  logistic_regression_tuned macro_f1=0.9758
  decision_tree_tuned    macro_f1=1.0000
  random_forest_tuned    macro_f1=1.0000
  extra_trees_tuned      macro_f1=0.9175
  lightgbm_tuned         macro_f1=1.0000

========================================================================
  Step 9 · Statistical Analysis, Pareto & Model Selection
========================================================================
  Pairwise comparisons: 55
  Pareto-optimal models: ['decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000002 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v62.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184431.json
  Registered model_id: 808df228-6287-4642-b07f-fec191af6d38
  Experiment JSON -> /app/experiments/experiment_20261128_184431.json
  HTML report     -> /app/experiments/report_20261128_184431.html
  PDF report      -> /app/experiments/report_20261128_184431.pdf
  Charts          -> /app/experiments/charts_20261128_184431

======================================================================
  BENCHMARK REPEAT 10/10 — GREEN PIPELINE
======================================================================

========================================================================
  Step 1 · Data Ingestion & Integrity
========================================================================
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(
  Loaded 1000 rows × 7 features (SHA-256: c68a778e13cc...)

========================================================================
  Step 2 · Dataset Profiling
========================================================================
  Task type: classification
  Size-aware tier: light

========================================================================
  Step 3 · Leakage Detection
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
  dummy                  macro_f1=0.2638 ± 0.0006 | energy=2.556e-06 kWh
  logistic_regression    macro_f1=0.9648 ± 0.0087 | energy=2.181e-06 kWh
  decision_tree          macro_f1=1.0000 ± 0.0000 | energy=1.548e-06 kWh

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
  Pareto-optimal models: ['decision_tree']
  Recommended : decision_tree
  Justification: 'decision_tree' achieves the best normalised balance of macro_f1 (1.0000) and training_energy_kwh (0.000002 kWh) among Pareto-optimal models that pass the quality gate (minimum macro_f1 = 0.995).

========================================================================
  Step 10 · Final Fit & Isolated Holdout Test Evaluation
========================================================================
18:44:43 [INFO] carbon_automl: [Task 4 cheap-first] Cheap models best score=1.0000 >= quality_floor (0.9950) - margin 
(0.0200). Skipping 3 heavy model(s) to save energy.
  Holdout test macro_f1: 1.0000
/app/carbon_automl/sustainability/energy_monitor.py:352: FutureWarning: The save_to_* parameters are deprecated and 
will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  return offline_cls(

========================================================================
  Step 11 · Feature Selection & Ablation Analysis
========================================================================
  Ablation analysis complete.

========================================================================
  Step 12 · Saving Artifacts, Carbon Passport & Report
========================================================================
  Model saved -> /app/models/decision_tree_c8ea14869ec1_v63.joblib
  Carbon Passport -> /app/experiments/carbon_passport_decision_tree_20261128_184445.json
  Registered model_id: ae2f13df-ff08-4d74-9a27-3ca6fb2a37cc
  Experiment JSON -> /app/experiments/experiment_20261128_184445.json
  HTML report     -> /app/experiments/report_20261128_184445.html
  PDF report      -> /app/experiments/report_20261128_184445.pdf
  Charts          -> /app/experiments/charts_20261128_184445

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
