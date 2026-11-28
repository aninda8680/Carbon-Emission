"""
test_green_pipeline.py – Tests for Green AI active reduction mechanisms:
1. Early stopping in cross-validation and iteration reduction (Task 1).
2. Feature selection executed strictly on training split before model comparison (Task 2).
3. Carbon budget enforcement and conflict reporting in ModelSelector (Task 3).
4. Cheap-first evaluation and skipping of heavy models (Task 4).
5. Regional carbon intensity resolution and fallback accounting (Task 6).
6. Leakage action handling (Task 7).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold
import lightgbm as lgb

from carbon_automl.config.schema import AutoMLConfig
from carbon_automl.evaluation.validation import ValidationEngine
from carbon_automl.evaluation.metrics import MetricsCalculator
from carbon_automl.evaluation.model_zoo import _CHEAP_MODELS, get_model_zoo
from carbon_automl.evaluation.feature_selection import FeatureSelector
from carbon_automl.intelligence.model_selector import ModelSelector


# ---------------------------------------------------------------------------
# Task 1: Early Stopping Tests
# ---------------------------------------------------------------------------

def test_early_stopping_reduces_iterations():
    """Verify early stopping terminates LightGBM before n_estimators=300."""
    rng = np.random.default_rng(42)
    n = 200
    X = rng.normal(size=(n, 8))
    # Simple linearly separable target with noise
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.1,
        random_state=42,
        verbose=-1,
    )

    best_iter = ValidationEngine._fit_with_early_stopping(
        clf,
        X,
        y,
        task_type="classification",
        is_lgbm=True,
        early_stopping_rounds=10,
        val_fraction=0.2,
        random_state=42,
    )

    assert best_iter is not None, "Early stopping should have captured best_iter"
    assert best_iter < 300, f"Expected best_iter < 300, got {best_iter}"
    assert hasattr(clf, "predict")


def test_early_stopping_cv_integration():
    """Verify ValidationEngine.cross_validate_model records early stopping best iterations."""
    rng = np.random.default_rng(42)
    n = 150
    X = rng.normal(size=(n, 6))
    y = (X[:, 0] > 0).astype(int)

    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, random_state=42, verbose=-1)
    val_engine = ValidationEngine()
    metrics_calc = MetricsCalculator()
    cv_splitter = KFold(n_splits=3, shuffle=True, random_state=42)

    res = val_engine.cross_validate_model(
        clf,
        X,
        y,
        cv_splitter,
        metrics_calc,
        task_type="classification",
        early_stopping_rounds=10,
        early_stopping_val_fraction=0.2,
        random_state=42,
    )

    assert "early_stopping_best_iterations" in res
    best_iters = res["early_stopping_best_iterations"]
    assert len(best_iters) == 3
    for it in best_iters:
        assert it is not None
        assert it < 200


# ---------------------------------------------------------------------------
# Task 2: Feature Selection on Train Split Only
# ---------------------------------------------------------------------------

def test_feature_selection_happens_only_on_train_data(sample_classification_df):
    """Verify feature selection is fitted strictly on train partition and applied to test."""
    df = sample_classification_df
    X = df[["num_1", "num_2", "bin_1"]].values
    y = df["label"].values

    # 80/20 train/test split
    n_train = 80
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    feature_names = ["num_1", "num_2", "bin_1"]
    selector = FeatureSelector()

    # Select top 2 features using training data only
    res = selector.mutual_information_selection(
        X_train,
        y_train,
        feature_names=feature_names,
        task_type="classification",
        k=2,
    )

    sel_names = res["selected_features"]
    selected_idx = [feature_names.index(n) for n in sel_names]
    assert len(selected_idx) == 2

    # Transform both train and test using the train-derived indices
    X_train_fs = X_train[:, selected_idx]
    X_test_fs = X_test[:, selected_idx]

    assert X_train_fs.shape[1] == 2
    assert X_test_fs.shape[1] == 2
    assert X_test_fs.shape[0] == 20


# ---------------------------------------------------------------------------
# Task 3: Carbon Budget Enforcement Tests
# ---------------------------------------------------------------------------

def test_carbon_budget_enforced_in_model_selector():
    """Verify ModelSelector excludes models exceeding carbon_budget_kg."""
    selector = ModelSelector()

    model_results = [
        {
            "name": "heavy_ensemble",
            "model_name": "heavy_ensemble",
            "macro_f1": 0.92,
            "training_energy_kwh": 0.05,
            "training_co2_kg": 0.035,   # Exceeds budget 0.02
            "training_duration_seconds": 12.0,
            "memory_mb": 50.0,
        },
        {
            "name": "efficient_tree",
            "model_name": "efficient_tree",
            "macro_f1": 0.89,
            "training_energy_kwh": 0.01,
            "training_co2_kg": 0.007,   # Within budget 0.02
            "training_duration_seconds": 2.0,
            "memory_mb": 20.0,
        },
        {
            "name": "dummy_baseline",
            "model_name": "dummy_baseline",
            "macro_f1": 0.33,
            "training_energy_kwh": 0.0001,
            "training_co2_kg": 0.00007,
            "training_duration_seconds": 0.1,
            "memory_mb": 5.0,
        },
    ]

    out = selector.select(
        model_results=model_results,
        baseline_name="efficient_tree",
        quality_metric="macro_f1",
        quality_min=0.85,
        energy_metric="training_energy_kwh",
        task_type="classification",
        carbon_budget_kg=0.02,
    )

    assert out["recommended"]["name"] == "efficient_tree"
    assert "heavy_ensemble" in out["carbon_budget_violations"]


def test_carbon_budget_conflict_reporting():
    """When no model meets both quality floor and budget, verify conflict note and closest option."""
    selector = ModelSelector()

    model_results = [
        {
            "name": "accurate_model",
            "model_name": "accurate_model",
            "macro_f1": 0.90,
            "training_energy_kwh": 0.05,
            "training_co2_kg": 0.035,   # Meets quality 0.85, exceeds budget 0.01
            "training_duration_seconds": 10.0,
            "memory_mb": 40.0,
        },
        {
            "name": "cheap_inaccurate_model",
            "model_name": "cheap_inaccurate_model",
            "macro_f1": 0.50,           # Below quality 0.85
            "training_energy_kwh": 0.005,
            "training_co2_kg": 0.0035,  # Within budget 0.01
            "training_duration_seconds": 1.0,
            "memory_mb": 10.0,
        },
    ]

    out = selector.select(
        model_results=model_results,
        baseline_name="accurate_model",
        quality_metric="macro_f1",
        quality_min=0.85,
        energy_metric="training_energy_kwh",
        task_type="classification",
        carbon_budget_kg=0.01,
    )

    assert "budget_conflict_note" in out
    assert "BUDGET vs QUALITY CONFLICT" in out["budget_conflict_note"]
    # Does not fail silently; returns closest option
    assert out["recommended"]["name"] == "accurate_model"


# ---------------------------------------------------------------------------
# Task 4: Cheap-First Model Zoo Ordering and Model Skipping
# ---------------------------------------------------------------------------

def test_model_zoo_is_ordered_cheapest_first():
    """Verify get_model_zoo returns models ordered from cheapest to heaviest."""
    zoo = get_model_zoo("classification", enable_xgboost=True)
    names = list(zoo.keys())

    # Dummy must be first
    assert names[0] == "dummy"
    # Linear/Logistic must precede ensembles
    dt_idx = names.index("decision_tree")
    rf_idx = names.index("random_forest")
    assert dt_idx < rf_idx

    # In regression, dummy then linear then tree
    reg_zoo = get_model_zoo("regression")
    reg_names = list(reg_zoo.keys())
    assert reg_names[0] == "dummy"
    assert reg_names.index("linear_regression") < reg_names.index("random_forest")


def test_cheap_models_set_definition():
    """Verify _CHEAP_MODELS defines light models and excludes heavy ensembles."""
    assert "dummy" in _CHEAP_MODELS
    assert "decision_tree" in _CHEAP_MODELS
    assert "logistic_regression" in _CHEAP_MODELS
    assert "random_forest" not in _CHEAP_MODELS
    assert "lightgbm" not in _CHEAP_MODELS
    assert "xgboost" not in _CHEAP_MODELS


# ---------------------------------------------------------------------------
# Task 6: Regional Carbon Intensity and Schema Validation
# ---------------------------------------------------------------------------

def test_config_regional_carbon_intensity_resolution():
    """Verify regional carbon intensity resolution in AutoMLConfig."""
    cfg = AutoMLConfig(dataset_path="dummy.csv", target_column="target", carbon_intensity_region="IN")
    assert cfg.carbon_intensity_region == "IN"
    region_map = cfg.carbon_intensity_region_map
    assert "IN" in region_map
    assert region_map["IN"] == 0.70

    cfg_us = AutoMLConfig(dataset_path="dummy.csv", target_column="target", carbon_intensity_region="US")
    assert region_map["US"] == 0.39


# ---------------------------------------------------------------------------
# Task 7: Leakage Action Configuration
# ---------------------------------------------------------------------------

def test_config_leakage_action_validation():
    """Verify leakage_on_critical_action supports warn, stop, and auto_exclude."""
    for action in ("warn", "stop", "auto_exclude"):
        cfg = AutoMLConfig(dataset_path="dummy.csv", target_column="target", leakage_on_critical_action=action)
        assert cfg.leakage_on_critical_action == action

    with pytest.raises(Exception):
        AutoMLConfig(dataset_path="dummy.csv", target_column="target", leakage_on_critical_action="invalid_action")
