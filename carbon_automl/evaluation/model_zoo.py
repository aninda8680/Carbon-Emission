"""
model_zoo.py – Returns a dict of model_name -> unfitted sklearn estimator.

Supports both classification and regression task types, with optional
XGBoost inclusion and size-aware defaults.

Task 1 (early stopping): LightGBM and XGBoost estimators returned here use
standard defaults; early stopping is applied during cross-validation by
ValidationEngine.cross_validate_model when early_stopping_rounds is set.
The stopping validation split is carved from each fold's training partition
only — the CV validation fold and the held-out test set are never involved.
"""
from __future__ import annotations

from typing import Any

SEED = 42

# Models evaluated cheapest-first (Task 4).
# Order: trivial → linear/logistic → tree → ensembles → boosting
_CHEAP_FIRST_ORDER_CLASSIFICATION = [
    "dummy",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
]
_CHEAP_FIRST_ORDER_REGRESSION = [
    "dummy",
    "linear_regression",
    "ridge",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
]

# Models considered "cheap" for the cheap-first skip heuristic (Task 4).
_CHEAP_MODELS = frozenset(
    ["dummy", "logistic_regression", "linear_regression", "ridge", "decision_tree"]
)


def get_model_zoo(
    task_type: str,
    enable_xgboost: bool = False,
    dataset_size: int = 1000,
    n_features: int = 10,
    random_state: int = SEED,
) -> dict[str, Any]:
    """Return a dict of model_name -> unfitted estimator, ordered cheapest-first.

    Parameters
    ----------
    task_type : str
        "classification" or "regression".
    enable_xgboost : bool
        Whether to include XGBoost when installed.
    dataset_size : int
        Number of rows in the dataset (kept for size-aware consumers).
    n_features : int
        Number of features (kept for size-aware consumers).
    random_state : int
        Random seed threaded to stochastic estimators.

    Returns
    -------
    dict[str, Any]
        Mapping of model name to an unfitted estimator instance,
        ordered from cheapest to most expensive (Task 4).
    """
    seed = random_state
    task = task_type.lower()

    if task == "classification":
        from sklearn.dummy import DummyClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
        from lightgbm import LGBMClassifier

        raw_zoo: dict[str, Any] = {
            "dummy": DummyClassifier(strategy="most_frequent"),
            "logistic_regression": LogisticRegression(
                max_iter=1000, random_state=seed
            ),
            "decision_tree": DecisionTreeClassifier(random_state=seed),
            "random_forest": RandomForestClassifier(
                n_estimators=100, random_state=seed, n_jobs=1
            ),
            "extra_trees": ExtraTreesClassifier(
                n_estimators=100, random_state=seed, n_jobs=1
            ),
            # verbose=-1 silences LightGBM's own output; early stopping is
            # applied externally via fit(callbacks=...) in ValidationEngine.
            "lightgbm": LGBMClassifier(n_jobs=1, verbose=-1, random_state=seed),
        }

        if enable_xgboost:
            try:
                from xgboost import XGBClassifier

                raw_zoo["xgboost"] = XGBClassifier(
                    n_jobs=1,
                    random_state=seed,
                    verbosity=0,
                    eval_metric="mlogloss",
                )
            except ImportError:
                pass  # XGBoost not installed – skip silently

        # Return in cheap-first order
        return _order_zoo(raw_zoo, _CHEAP_FIRST_ORDER_CLASSIFICATION)

    elif task == "regression":
        from sklearn.dummy import DummyRegressor
        from sklearn.linear_model import LinearRegression, Ridge
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
        from lightgbm import LGBMRegressor

        raw_reg_zoo: dict[str, Any] = {
            "dummy": DummyRegressor(),
            "linear_regression": LinearRegression(),
            "ridge": Ridge(random_state=seed),
            "decision_tree": DecisionTreeRegressor(random_state=seed),
            "random_forest": RandomForestRegressor(
                n_estimators=100, random_state=seed, n_jobs=1
            ),
            "extra_trees": ExtraTreesRegressor(
                n_estimators=100, random_state=seed, n_jobs=1
            ),
            "lightgbm": LGBMRegressor(n_jobs=1, verbose=-1, random_state=seed),
        }

        if enable_xgboost:
            try:
                from xgboost import XGBRegressor

                raw_reg_zoo["xgboost"] = XGBRegressor(
                    n_jobs=1,
                    random_state=seed,
                    verbosity=0,
                )
            except ImportError:
                pass  # XGBoost not installed – skip silently

        return _order_zoo(raw_reg_zoo, _CHEAP_FIRST_ORDER_REGRESSION)

    else:
        raise ValueError(
            f"Unsupported task_type '{task_type}'. "
            "Expected 'classification' or 'regression'."
        )


def _order_zoo(
    zoo: dict[str, Any],
    order: list[str],
) -> dict[str, Any]:
    """Return zoo reordered by *order* (cheap-first), appending unknowns at end."""
    ordered: dict[str, Any] = {}
    for name in order:
        if name in zoo:
            ordered[name] = zoo[name]
    # append any model not covered by the order list
    for name, est in zoo.items():
        if name not in ordered:
            ordered[name] = est
    return ordered

