"""
Pydantic v2 configuration schema for the Carbon-Aware AutoML framework.

This module defines the validated configuration model that governs all aspects
of a training run: data loading, validation strategy, carbon accounting, and
leakage detection thresholds.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class CarbonAutoMLConfig(BaseModel):
    """
    Validated configuration for a Carbon-Aware AutoML training run.

    All fields have sensible defaults so the user only needs to specify
    ``dataset_path`` and ``target_column`` to get started.
    """

    # ------------------------------------------------------------------ #
    # Data                                                                 #
    # ------------------------------------------------------------------ #
    dataset_path: str = Field(..., description="Absolute or relative path to the dataset file (.csv or .parquet).")
    target_column: str = Field(..., description="Name of the column to predict.")
    task_type: Literal["auto", "classification", "regression"] = Field(
        "auto",
        description="ML task type. 'auto' infers from target cardinality.",
    )
    exclude_columns: list[str] = Field(
        default_factory=list,
        description="Columns to drop before modelling (e.g. identifiers, leaky features).",
    )
    group_column: str | None = Field(
        None,
        description="Column used for group-aware splitting (GroupKFold / group_kfold strategy).",
    )
    timestamp_column: str | None = Field(
        None,
        description="Column used for time-ordered splitting (time_series strategy).",
    )

    # ------------------------------------------------------------------ #
    # Reproducibility                                                      #
    # ------------------------------------------------------------------ #
    random_seed: int = Field(42, description="Global random seed for reproducibility.")

    # ------------------------------------------------------------------ #
    # Validation                                                           #
    # ------------------------------------------------------------------ #
    validation_strategy: Literal[
        "stratified_kfold", "kfold", "group_kfold", "stratified_group_kfold", "time_series"
    ] = Field(
        "stratified_kfold",
        description="Cross-validation strategy.",
    )
    n_folds: int = Field(5, ge=2, description="Number of CV folds.")
    n_repeats: int = Field(3, ge=1, description="Number of repeated CV rounds.")

    # ------------------------------------------------------------------ #
    # Optimisation & Quality Protection                                    #
    # ------------------------------------------------------------------ #
    trial_budget: int = Field(30, ge=1, description="Maximum number of HPO trials.")
    quality_tolerance: float = Field(
        0.005,
        ge=0.0,
        description=(
            "Maximum allowed quality drop from baseline (e.g. 0.005 = 0.5 percentage points)."
        ),
    )
    critical_class_recall_constraints: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Optional per-class minimum recall constraints (e.g. {'Severe': 0.85}). "
            "Models violating any constraint are excluded from recommendation."
        ),
    )
    regression_tolerances: dict[str, float] = Field(
        default_factory=lambda: {"r2": 0.005, "rmse_rel": 0.05, "mae_rel": 0.05},
        description="Configurable absolute/relative tolerances for regression metrics (R², RMSE, MAE).",
    )
    adaptive_optimization: bool = Field(
        True,
        description="Enable size- and complexity-aware adaptive model/tuning strategy.",
    )

    # ------------------------------------------------------------------ #
    # Carbon accounting                                                    #
    # ------------------------------------------------------------------ #
    carbon_intensity_kg_per_kwh: float = Field(
        0.7,
        gt=0.0,
        description="Grid carbon intensity in kg CO₂e / kWh. Default: India national average.",
    )
    carbon_intensity_source: str = Field(
        "user_configured",
        description="Provenance of the grid carbon intensity value (e.g. user_configured, electricitymap, watttime).",
    )
    carbon_budget_kg: float | None = Field(
        None,
        description="Optional hard carbon budget in kg CO₂e. Training stops early if exceeded.",
    )
    real_time_carbon_api_url: str | None = Field(
        None,
        description="Optional external grid carbon-intensity forecast API endpoint for experimental CarbonScheduler.",
    )

    # ------------------------------------------------------------------ #
    # Outputs                                                              #
    # ------------------------------------------------------------------ #
    output_dir: str = Field("experiments", description="Directory for experiment artefacts.")
    models_dir: str = Field("models", description="Directory for saved model artefacts.")

    # ------------------------------------------------------------------ #
    # Models                                                               #
    # ------------------------------------------------------------------ #
    enable_xgboost: bool = Field(
        False,
        description="Include XGBoost in the model search (requires xgboost to be installed).",
    )

    # ------------------------------------------------------------------ #
    # Energy measurement                                                   #
    # ------------------------------------------------------------------ #
    measurement_repetitions: int = Field(
        10,
        ge=1,
        description="Number of times each energy measurement is repeated for averaging.",
    )

    # ------------------------------------------------------------------ #
    # Leakage detection                                                    #
    # ------------------------------------------------------------------ #
    leakage_single_feature_threshold: float = Field(
        0.95,
        gt=0.0,
        le=1.0,
        description=(
            "Single-feature accuracy threshold above which a feature is "
            "flagged as potentially leaky."
        ),
    )
    leakage_correlation_threshold: float = Field(
        0.95,
        gt=0.0,
        le=1.0,
        description=(
            "Pearson |r| threshold with the target above which a numerical "
            "feature is flagged as potentially leaky."
        ),
    )
    leakage_on_critical_action: Literal["warn", "stop", "auto_exclude"] = Field(
        "warn",
        description=(
            "What to do when critical leakage is detected. "
            "'warn' (default): print a prominent warning and continue. "
            "'stop': raise RuntimeError and abort the pipeline. "
            "'auto_exclude': remove the leaky column(s) automatically and continue."
        ),
    )

    # ------------------------------------------------------------------ #
    # Task 1 – Early Stopping                                              #
    # ------------------------------------------------------------------ #
    early_stopping_enabled: bool = Field(
        True,
        description=(
            "Enable LightGBM (and XGBoost if enabled) early stopping during "
            "cross-validation to reduce unnecessary training iterations."
        ),
    )
    early_stopping_rounds: int = Field(
        20,
        ge=1,
        description=(
            "Number of rounds without improvement before stopping a boosting "
            "run early. Applies to LightGBM and XGBoost."
        ),
    )
    early_stopping_val_fraction: float = Field(
        0.15,
        gt=0.0,
        lt=1.0,
        description=(
            "Fraction of each CV training fold used as the early-stopping "
            "validation split (taken from the fold's training partition only)."
        ),
    )

    # ------------------------------------------------------------------ #
    # Task 2 – Feature Selection (before model comparison)                 #
    # ------------------------------------------------------------------ #
    feature_selection_enabled: bool = Field(
        True,
        description=(
            "Run mutual-information feature selection on the preprocessed "
            "training data BEFORE model cross-validation."
        ),
    )
    feature_selection_k: int | None = Field(
        None,
        description=(
            "Number of top MI features to keep. None = keep top 70%% of features "
            "(or all if fewer than 3 features)."
        ),
    )
    feature_selection_threshold: float | None = Field(
        None,
        description=(
            "MI score threshold: drop features whose score is below this value. "
            "Takes precedence over feature_selection_k when set."
        ),
    )

    # ------------------------------------------------------------------ #
    # Task 4 – Cheap-First Evaluation                                      #
    # ------------------------------------------------------------------ #
    cheap_first_enabled: bool = Field(
        True,
        description=(
            "Evaluate cheap models first (Dummy → Linear/Logistic → "
            "DecisionTree → ensembles/boosting). Skip heavy models and "
            "Optuna tuning when a cheaper model already satisfies the "
            "quality floor within cheap_first_margin."
        ),
    )
    cheap_first_margin: float = Field(
        0.02,
        ge=0.0,
        description=(
            "A cheap model that reaches baseline_quality - cheap_first_margin "
            "causes all heavier models to be skipped."
        ),
    )

    # ------------------------------------------------------------------ #
    # Task 5 – Green-Proof Benchmark                                       #
    # ------------------------------------------------------------------ #
    green_proof_n_repeats: int = Field(
        3,
        ge=1,
        description=(
            "Number of times each pipeline (naive and green) is repeated "
            "in the green-proof benchmark for mean / std reporting."
        ),
    )

    # ------------------------------------------------------------------ #
    # Task 6 – Carbon Measurement Trust                                    #
    # ------------------------------------------------------------------ #
    short_run_min_repeats: int = Field(
        3,
        ge=1,
        description=(
            "Minimum number of repetitions for any measurement whose "
            "wall-clock duration is below 1 second. Averages out the "
            "±100%% uncertainty of sub-second CPU-load samples."
        ),
    )
    carbon_intensity_region: str | None = Field(
        None,
        description=(
            "Optional ISO region/country code (e.g. 'IN', 'DE') for per-region "
            "carbon intensity. When set, overrides carbon_intensity_kg_per_kwh "
            "if a known intensity can be looked up for the region."
        ),
    )
    # Regional carbon intensities (kg CO₂e/kWh) – user can extend this dict.
    carbon_intensity_region_map: dict[str, float] = Field(
        default_factory=lambda: {
            "IN": 0.70,   # India national average (CEA 2022-23)
            "US": 0.39,   # US average (EPA eGrid 2022)
            "DE": 0.37,   # Germany (UBA 2023)
            "FR": 0.052,  # France (largely nuclear)
            "GB": 0.21,   # Great Britain (DESNZ 2023)
            "CN": 0.55,   # China (IEA 2022)
            "AU": 0.59,   # Australia (DISER 2022)
            "CA": 0.13,   # Canada (CER 2022)
            "BR": 0.074,  # Brazil (largely hydro)
            "JP": 0.44,   # Japan (METI 2022)
        },
        description=(
            "Mapping of ISO country/region code to kg CO₂e/kWh. "
            "Used when carbon_intensity_region is set."
        ),
    )

    # ------------------------------------------------------------------ #
    # Validators                                                           #
    # ------------------------------------------------------------------ #
    @field_validator("exclude_columns", mode="before")
    @classmethod
    def _coerce_exclude_columns(cls, v: object) -> list[str]:
        """Accept None as an empty list."""
        if v is None:
            return []
        return list(v)

    @model_validator(mode="after")
    def _check_group_and_timestamp_consistency(self) -> "CarbonAutoMLConfig":
        """Warn-level consistency: group_kfold requires group_column, time_series requires timestamp_column."""
        if self.validation_strategy in ("group_kfold", "stratified_group_kfold") and self.group_column is None:
            raise ValueError(
                f"validation_strategy='{self.validation_strategy}' requires 'group_column' to be set."
            )
        if self.validation_strategy == "time_series" and self.timestamp_column is None:
            raise ValueError(
                "validation_strategy='time_series' requires 'timestamp_column' to be set."
            )
        return self

    @field_validator("early_stopping_val_fraction", mode="before")
    @classmethod
    def _coerce_es_val_fraction(cls, v: object) -> float:
        v = float(v)
        if not (0.0 < v < 1.0):
            raise ValueError("early_stopping_val_fraction must be in (0, 1).")
        return v

    model_config = {"extra": "forbid", "validate_assignment": True}


# Backward-compatible alias
AutoMLConfig = CarbonAutoMLConfig
