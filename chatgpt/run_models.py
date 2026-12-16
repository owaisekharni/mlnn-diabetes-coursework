import os

# Restrict computation to one thread
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
):
    os.environ[variable] = "1"

import json
import re
import warnings

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from sklearn.experimental import enable_iterative_imputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    precision_score,
    matthews_corrcoef,
    f1_score,
    log_loss,
    confusion_matrix,
    make_scorer
)

from xgboost import XGBClassifier


# ============================================================
# 1. Configuration
# ============================================================

SEED = 661
CURVE_HOLDOUT = 0.20
N_FOLDS = 5
IMPUTATION_ROUNDS = 20
THRESHOLD = 0.50
DPI = 300

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
DATA_FILE = DATA_DIR / "MLNN_assignment_data_2026A.xlsx"

PLOTS_DIR = SCRIPT_DIR / "plots"
SUMMARY_FILE = SCRIPT_DIR / "results_summary.json"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def relative_path(path):
    """Return a project-relative path for printed output."""
    return path.relative_to(PROJECT_DIR).as_posix()


FEATURES = [
    "Pregnancies",
    "Glucose",
    "Blood Pressure",
    "Skin Thickness",
    "Insulin",
    "BMI",
    "Pedigree",
    "Age"
]

TARGET = "Outcome"

ZERO_AS_MISSING = [
    "Glucose",
    "Blood Pressure",
    "Skin Thickness",
    "Insulin",
    "BMI"
]

FLAG_NAMES = [f"{feature} missing" for feature in FEATURES]
ALL_FEATURE_NAMES = FEATURES + FLAG_NAMES

MISSING_AGE_LABEL = "Missing / Out-of-range"

AGE_BANDS = [
    "18–29",
    "30–39",
    "40–49",
    "50–59",
    "60–100",
    MISSING_AGE_LABEL
]

GLUCOSE_BANDS = [
    "<100",
    "100–125",
    "126–159",
    "160+"
]

SPLITS = {
    "81_19": 0.19,
    "66_34": 0.34
}


# ============================================================
# 2. Greyscale plotting settings
# ============================================================

LIGHT_GREY = "#cccccc"
MID_GREY = "#777777"
DARK_GREY = "#444444"
MEDIAN_COLOUR = "#222222"

mpl.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "text.color": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": False
})


def save_plot(fig, filename):
    fig.savefig(
        PLOTS_DIR / f"{filename}.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.25,
        facecolor="white"
    )
    plt.close(fig)


def outside_legend(fig, ax, columns=2):
    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=columns,
        frameon=False,
        columnspacing=2.0,
        handlelength=3
    )


# ============================================================
# 3. Raw missing markers and outcome labels
# ============================================================

RAW_GAP_MARKERS = {
    "",
    "?",
    "n/a",
    "na",
    "none",
    "null",
    "missing",
    "-999",
    "-999.0"
}

OUTCOME_MAPPING = {
    "positive": 1,
    "pos": 1,
    "yes": 1,
    "true": 1,
    "1": 1,
    "1.0": 1,
    "negative": 0,
    "neg": 0,
    "no": 0,
    "false": 0,
    "0": 0,
    "0.0": 0
}


def normalise_text(value):
    return (
        str(value)
        .strip()
        .strip('"')
        .strip("'")
        .strip()
        .lower()
    )


def is_raw_gap(value):
    if pd.isna(value):
        return True

    return normalise_text(value) in RAW_GAP_MARKERS


def raw_marker_name(value):
    if pd.isna(value):
        return "<blank>"

    if isinstance(value, str) and value == "":
        return "<blank>"

    # Preserve original spaces and capitalisation
    return repr(value)


# ============================================================
# 4. Feature and outcome repairs
# ============================================================

def repair_feature(value):
    if is_raw_gap(value):
        return np.nan

    if not isinstance(value, str):
        return float(value)

    text = normalise_text(value)

    if text == "zero":
        return 0.0

    # Remove recognised measurement units
    text = re.sub(
        r"\s*(mg/dl|mmhg|kg/m2|kg/m²)$",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Convert decimal commas
    text = text.replace(",", ".")

    try:
        number = float(text.strip())
    except ValueError:
        return np.nan

    return number if np.isfinite(number) else np.nan


def repair_outcome(value):
    if is_raw_gap(value):
        return np.nan

    if isinstance(value, str):
        text = normalise_text(value)
        return OUTCOME_MAPPING.get(text, np.nan)

    if value in (0, 1):
        return int(value)

    return np.nan


# ============================================================
# 5. Read workbook and audit before deduplication
# ============================================================

def load_and_clean_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Workbook not found: {relative_path(DATA_FILE)}"
        )

    # Preserve raw text markers before automatic NA conversion
    raw = pd.read_excel(
        DATA_FILE,
        sheet_name="Data",
        header=1,
        dtype=object,
        keep_default_na=False,
        na_filter=False,
        engine="openpyxl"
    )

    if raw.shape[1] != 9:
        raise ValueError(
            f"Expected 9 columns, found {raw.shape[1]}"
        )

    raw.columns = FEATURES + [TARGET]

    # Preserve original Excel row numbers
    raw.index = pd.Index(
        range(3, 3 + len(raw)),
        name="excel_row"
    )

    cleaned = pd.DataFrame(index=raw.index)

    raw_markers = Counter()
    raw_markers_by_column = {}
    feature_repairs = Counter()
    outcome_repairs = Counter()
    unsuccessful_repairs = Counter()
    raw_text_values = Counter()

    for column in raw.columns:
        converted = []
        column_markers = Counter()

        for value in raw[column]:
            is_text = isinstance(value, str)

            if is_text:
                raw_text_values[column] += 1

            # Count original missing markers separately
            if is_raw_gap(value):
                marker = raw_marker_name(value)

                raw_markers[marker] += 1
                column_markers[marker] += 1

                converted.append(np.nan)
                continue

            if column == TARGET:
                repaired = repair_outcome(value)

                if is_text and pd.notna(repaired):
                    outcome_repairs[column] += 1

            else:
                repaired = repair_feature(value)

                if is_text and pd.notna(repaired):
                    feature_repairs[column] += 1

            if pd.isna(repaired):
                unsuccessful_repairs[column] += 1

            converted.append(repaired)

        cleaned[column] = converted
        raw_markers_by_column[column] = dict(column_markers)

    # Calculate audit figures before removing duplicate rows
    original_rows = len(cleaned)
    raw_gap_total = sum(raw_markers.values())

    successful_feature_strings = sum(feature_repairs.values())
    successful_outcome_strings = sum(outcome_repairs.values())

    invalid_zeros_before_deduplication = (
        cleaned[ZERO_AS_MISSING]
        .eq(0)
        .sum()
        .to_dict()
    )

    invalid_age_before_deduplication = int(
        (
            cleaned["Age"].notna()
            & ~cleaned["Age"].between(18, 100)
        ).sum()
    )

    # Remove exact duplicates across all nine cleaned columns
    duplicate_mask = cleaned.duplicated(
        subset=FEATURES + [TARGET],
        keep="first"
    )

    duplicate_rows = cleaned.index[duplicate_mask].tolist()
    duplicate_count = int(duplicate_mask.sum())

    cleaned = cleaned.loc[~duplicate_mask].copy()

    # Retain all records with missing predictor measurements
    if cleaned[TARGET].isna().any():
        raise ValueError(
            "Missing or unrecognised outcome labels found."
        )

    if not cleaned[TARGET].isin([0, 1]).all():
        raise ValueError("Outcome must contain only 0 and 1.")

    cleaned[TARGET] = cleaned[TARGET].astype(int)

    audit = {
        "original_rows": original_rows,
        "original_feature_count": len(FEATURES),
        "raw_gap_marker_count": raw_gap_total,
        "raw_gap_markers": dict(raw_markers),
        "raw_gap_markers_by_column": raw_markers_by_column,
        "raw_string_cells_by_column": dict(raw_text_values),

        "successfully_repaired_feature_strings":
            successful_feature_strings,

        "successfully_repaired_outcome_strings":
            successful_outcome_strings,

        "successful_feature_repairs_by_column": {
            column: feature_repairs[column]
            for column in FEATURES
        },

        "successful_outcome_repairs": dict(outcome_repairs),
        "unsuccessful_repairs": dict(unsuccessful_repairs),

        "invalid_zeros_before_deduplication":
            invalid_zeros_before_deduplication,

        "invalid_ages_before_deduplication":
            invalid_age_before_deduplication,

        "exact_duplicates_removed": duplicate_count,
        "removed_excel_rows": duplicate_rows,
        "retained_rows": len(cleaned),

        "class_counts": (
            cleaned[TARGET]
            .value_counts()
            .sort_index()
            .to_dict()
        ),

        "class_percentages": (
            cleaned[TARGET]
            .value_counts(normalize=True)
            .sort_index()
            .mul(100)
            .to_dict()
        )
    }

    return cleaned, audit


# ============================================================
# 6. Domain masking transformer
# ============================================================

class DomainMasker(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        result = X.copy()

        # Mask invalid measurement zeros
        result[ZERO_AS_MISSING] = (
            result[ZERO_AS_MISSING].replace(0, np.nan)
        )

        # Keep ages from 18 to 100 inclusive
        result["Age"] = result["Age"].where(
            result["Age"].between(18, 100)
        )

        return result

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


# ============================================================
# 7. Missingness flag transformer
# ============================================================

class MissingFlagAdder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        result = X.copy()

        # Generate all eight flags before imputation
        flags = X[FEATURES].isna().astype(float)
        flags.columns = FLAG_NAMES

        return pd.concat([result, flags], axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ALL_FEATURE_NAMES, dtype=object)


# ============================================================
# 8. Complete sklearn pipeline
# ============================================================

def make_pipeline(family):
    imputer = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=IMPUTATION_ROUNDS,
        tol=0,
        random_state=SEED,
        skip_complete=False,
        keep_empty_features=True
    )

    # Original measurements enter the imputer.
    # Missingness flags pass through unchanged.
    filling = ColumnTransformer(
        transformers=[
            ("measurements", imputer, FEATURES),
            ("flags", "passthrough", FLAG_NAMES)
        ],
        remainder="drop",
        verbose_feature_names_out=False,
        n_jobs=1
    )

    if family == "RF":
        classifier = RandomForestClassifier(
            random_state=SEED,
            n_jobs=1,
            class_weight=None
        )

    elif family == "XGB":
        classifier = XGBClassifier(
            objective="binary:logistic",
            random_state=SEED,
            n_jobs=1,
            nthread=1,
            eval_metric="logloss",
            scale_pos_weight=1
        )

    else:
        raise ValueError(f"Unknown model family: {family}")

    return Pipeline(
        steps=[
            ("mask", DomainMasker()),
            ("flags", MissingFlagAdder()),
            ("fill", filling),
            ("scale", StandardScaler()),
            ("model", classifier)
        ]
    )


# ============================================================
# 9. Hyperparameter grids
# ============================================================

PARAM_GRIDS = {
    "RF": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, None],
        "model__min_samples_leaf": [2, 5]
    },

    "XGB": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [2, 4],
        "model__learning_rate": [0.03, 0.10],
        "model__min_child_weight": [1, 5]
    }
}


# ============================================================
# 10. Evaluation metrics
# ============================================================

def calculate_metrics(y_true, probability):
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        prediction,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else np.nan
    )

    return {
        "PR_AUC": average_precision_score(
            y_true, probability
        ),

        "specificity": specificity,

        "ROC_AUC": roc_auc_score(
            y_true, probability
        ),

        "accuracy": accuracy_score(
            y_true, prediction
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, prediction
        ),

        "recall": recall_score(
            y_true, prediction, zero_division=0
        ),

        "precision": precision_score(
            y_true, prediction, zero_division=0
        ),

        "MCC": matthews_corrcoef(
            y_true, prediction
        ),

        "F1": f1_score(
            y_true, prediction, zero_division=0
        ),

        "log_loss": log_loss(
            y_true, probability, labels=[0, 1]
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# ============================================================
# 11. GridSearchCV scoring and selection
# ============================================================

def specificity_from_probability(y_true, probability):
    probability = np.asarray(probability)
    prediction = (probability >= THRESHOLD).astype(int)

    return recall_score(
        y_true,
        prediction,
        pos_label=0,
        zero_division=0
    )


SCORING = {
    "PR_AUC": "average_precision",

    "specificity": make_scorer(
        specificity_from_probability,
        response_method="predict_proba"
    )
}


def select_best_grid_index(cv_results):
    pr_auc = np.asarray(
        cv_results["mean_test_PR_AUC"]
    )

    specificity = np.asarray(
        cv_results["mean_test_specificity"]
    )

    valid = (
        np.isfinite(pr_auc)
        & np.isfinite(specificity)
    )

    if not valid.any():
        raise ValueError("No valid grid-search candidates.")

    valid_indices = np.flatnonzero(valid)

    # Highest PR AUC first, specificity breaks ties
    best_index = max(
        valid_indices,
        key=lambda i: (
            pr_auc[i],
            specificity[i]
        )
    )

    return int(best_index)


# ============================================================
# 12. Pipeline fitting and GridSearchCV
# ============================================================

def fit_with_fixed_imputation(estimator, X, y):
    # tol=0 deliberately forces all 20 imputation rounds.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*Early stopping criterion not reached.*",
            category=ConvergenceWarning
        )

        estimator.fit(X, y)

    return estimator


def check_imputation_rounds(pipeline):
    fitted_imputer = (
        pipeline
        .named_steps["fill"]
        .named_transformers_["measurements"]
    )

    if fitted_imputer.n_iter_ != IMPUTATION_ROUNDS:
        raise RuntimeError(
            "Unexpected number of imputation rounds."
        )

    return int(fitted_imputer.n_iter_)


def run_grid_search(family, X_pool, y_pool):
    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    # GridSearchCV receives the complete pipeline.
    # Each fold fits its own preprocessing and classifier.
    search = GridSearchCV(
        estimator=make_pipeline(family),
        param_grid=PARAM_GRIDS[family],
        scoring=SCORING,
        refit=select_best_grid_index,
        cv=cv,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
        verbose=0
    )

    fit_with_fixed_imputation(search, X_pool, y_pool)

    best_pipeline = search.best_estimator_
    check_imputation_rounds(best_pipeline)

    cv_results = search.cv_results_
    best_index = search.best_index_

    # Export the results already calculated by GridSearchCV
    candidate_results = []

    for i, parameters in enumerate(cv_results["params"]):
        candidate_results.append({
            "parameters": parameters,
            "mean_PR_AUC": cv_results["mean_test_PR_AUC"][i],
            "std_PR_AUC": cv_results["std_test_PR_AUC"][i],

            "mean_specificity":
                cv_results["mean_test_specificity"][i],

            "std_specificity":
                cv_results["std_test_specificity"][i],

            "fold_PR_AUC": [
                cv_results[f"split{k}_test_PR_AUC"][i]
                for k in range(N_FOLDS)
            ],

            "fold_specificity": [
                cv_results[f"split{k}_test_specificity"][i]
                for k in range(N_FOLDS)
            ],

            "selected": i == best_index
        })

    summary = {
        "search_method": "GridSearchCV",
        "number_of_candidates": len(cv_results["params"]),
        "number_of_folds": search.n_splits_,
        "best_index": best_index,
        "best_parameters": search.best_params_,

        "best_mean_PR_AUC":
            cv_results["mean_test_PR_AUC"][best_index],

        "best_mean_specificity":
            cv_results["mean_test_specificity"][best_index],

        "candidates": candidate_results
    }

    return best_pipeline, summary


# ============================================================
# 13. Model parameters and feature rankings
# ============================================================

def extract_parameters(pipeline):
    model = pipeline.named_steps["model"]

    if isinstance(model, RandomForestClassifier):
        return {
            "classifier": "RandomForestClassifier",
            "parameters": model.get_params(deep=False)
        }

    booster = model.get_booster()

    config = json.loads(
        booster.save_config()
    )["learner"]

    # Remove unnecessary internal random-state vector
    config["generic_param"].pop("rng_state", None)

    tree_parameters = (
        config["gradient_booster"]
        .get("tree_train_param", {})
    )

    return {
        "classifier": "XGBClassifier",

        "parameters": {
            "n_estimators": booster.num_boosted_rounds(),
            "max_depth": int(tree_parameters["max_depth"]),
            "learning_rate": float(tree_parameters["learning_rate"]),

            "min_child_weight":
                float(tree_parameters["min_child_weight"]),

            "subsample": float(tree_parameters["subsample"]),

            "colsample_bytree":
                float(tree_parameters["colsample_bytree"]),

            "reg_alpha": float(tree_parameters["reg_alpha"]),
            "reg_lambda": float(tree_parameters["reg_lambda"]),
            "gamma": float(tree_parameters["gamma"]),
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": SEED,
            "n_jobs": 1,
            "nthread": 1,
            "scale_pos_weight": 1
        },

        "fitted_booster_configuration": config
    }


def extract_feature_ranks(pipeline):
    model = pipeline.named_steps["model"]
    importances = model.feature_importances_

    if len(importances) != len(ALL_FEATURE_NAMES):
        raise ValueError(
            "Feature names and importances do not match."
        )

    ranking = sorted(
        zip(ALL_FEATURE_NAMES, importances),
        key=lambda item: -item[1]
    )

    return [
        {
            "rank": rank,
            "feature": feature,
            "importance": float(importance)
        }
        for rank, (feature, importance)
        in enumerate(ranking, start=1)
    ]


# ============================================================
# 14. Stratified split helpers
# ============================================================

def stratified_split(indices, y, test_size):
    return train_test_split(
        indices,
        test_size=test_size,
        random_state=SEED,
        shuffle=True,
        stratify=y.loc[indices]
    )


def partition_summary(indices, y):
    counts = (
        y.loc[indices]
        .value_counts()
        .sort_index()
    )

    return {
        "rows": len(indices),
        "negative": int(counts.get(0, 0)),
        "positive": int(counts.get(1, 0)),
        "positive_percentage": float(
            y.loc[indices].mean() * 100
        ),
        "excel_rows": list(indices)
    }


def get_fold_membership(X_pool, y_pool):
    cv = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    folds = []

    for fold, (training, validation) in enumerate(
        cv.split(X_pool, y_pool),
        start=1
    ):
        folds.append({
            "fold": fold,
            "training_rows": len(training),
            "validation_rows": len(validation),

            "training_excel_rows":
                X_pool.index[training].tolist(),

            "validation_excel_rows":
                X_pool.index[validation].tolist()
        })

    return folds


# ============================================================
# 15. Age bands
# ============================================================

def make_age_bands(age):
    valid_age = age.where(
        age.between(18, 100)
    )

    bands = pd.cut(
        valid_age,
        bins=[18, 30, 40, 50, 60, 101],
        labels=AGE_BANDS[:-1],
        right=False
    )

    return (
        bands.astype(object)
        .fillna(MISSING_AGE_LABEL)
    )


# ============================================================
# 16. Class distribution
# ============================================================

def plot_class_distribution(y):
    counts = (
        y.value_counts()
        .reindex([0, 1], fill_value=0)
    )

    percentages = counts / len(y) * 100
    majority = percentages.max()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    bars = ax.bar(
        ["Negative", "Positive"],
        percentages,
        color=[LIGHT_GREY, "#666666"],
        edgecolor="#333333",
        linewidth=0.7,
        width=0.55
    )

    for bar, count, percentage in zip(
        bars,
        counts,
        percentages
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            percentage + 2.5,
            f"{count} ({percentage:.1f}%)",
            ha="center",
            va="bottom",
            rotation=0,
            fontsize=11
        )

    ax.axhline(
        majority,
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label=f"Majority share ({majority:.1f}%)"
    )

    ax.set_ylim(0, max(85, majority + 15))
    ax.set_ylabel("Records (%)")
    ax.set_title("Outcome distribution", pad=14)

    outside_legend(fig, ax, columns=1)
    save_plot(fig, "classes")


# ============================================================
# 17. Histograms by outcome
# ============================================================

def plot_histograms(plot_data, y):
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(15, 7),
        layout="constrained"
    )

    median_summary = {}

    for ax, feature in zip(axes.flat, FEATURES):
        observed = plot_data[feature].dropna()
        bins = np.histogram_bin_edges(observed, bins=18)

        median_summary[feature] = {}

        for outcome, colour, linestyle in [
            (0, LIGHT_GREY, "-"),
            (1, "#666666", "--")
        ]:
            values = plot_data.loc[
                y == outcome,
                feature
            ].dropna()

            median = values.median()
            median_summary[feature][str(outcome)] = median

            ax.hist(
                values,
                bins=bins,
                color=colour,
                alpha=0.78,
                label="Negative" if outcome == 0 else "Positive"
            )

            ax.axvline(
                median,
                color=MEDIAN_COLOUR,
                linestyle=linestyle,
                linewidth=2,
                label=f"Median {outcome}",
                zorder=5
            )

        ax.set_title(feature)
        ax.set_ylabel("Count")

    outside_legend(fig, axes.flat[0], columns=4)
    save_plot(fig, "histograms")

    return median_summary


# ============================================================
# 18. Lower-triangle Kendall tau heatmap
# ============================================================

def plot_kendall(plot_data, y):
    # Calculate using masked observations before imputation
    correlation_data = plot_data.copy()
    correlation_data[TARGET] = y

    tau = correlation_data.corr(method="kendall")

    upper_triangle = np.triu(
        np.ones(tau.shape, dtype=bool),
        k=1
    )

    masked_tau = np.ma.masked_array(
        tau.to_numpy(),
        mask=upper_triangle
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    image = ax.imshow(
        masked_tau,
        cmap="Greys",
        vmin=-1,
        vmax=1,
        interpolation="nearest"
    )

    for row, column in zip(*np.tril_indices(len(tau))):
        value = tau.iloc[row, column]

        if not np.isfinite(value):
            continue

        ax.text(
            column,
            row,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if value > 0.17 else "black"
        )

    ax.set_xticks(
        range(len(tau)),
        tau.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticks(
        range(len(tau)),
        tau.columns
    )

    ax.set_title(
        "Kendall's τ correlation matrix",
        pad=15
    )

    colourbar = fig.colorbar(
        image,
        ax=ax,
        shrink=0.8
    )

    colourbar.set_label("Kendall's τ")

    save_plot(fig, "kendall")

    return tau.to_dict()


# ============================================================
# 19. Grouped greyscale bar chart
# ============================================================

def grouped_chart(frame, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(12, 5))

    colours = plt.cm.Greys(
        np.linspace(0.25, 0.90, len(frame.columns))
    )

    positions = np.arange(len(frame))
    width = 0.80 / len(frame.columns)

    for i, column in enumerate(frame.columns):
        offset = (
            i - (len(frame.columns) - 1) / 2
        ) * width

        values = frame[column].to_numpy(dtype=float)
        valid = np.isfinite(values)

        ax.bar(
            positions[valid] + offset,
            values[valid],
            width=width,
            color=colours[i],
            edgecolor="#222222",
            linewidth=0.7,
            label=column
        )

    ax.set_xticks(
        positions,
        frame.index,
        rotation=0
    )

    ax.set_xlim(-0.60, len(frame) - 0.40)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=14)

    ax.yaxis.set_major_formatter(
        mpl.ticker.PercentFormatter(100)
    )

    outside_legend(
        fig,
        ax,
        columns=len(frame.columns)
    )

    save_plot(fig, filename)


# ============================================================
# 20. Positive rates by glucose and age
# ============================================================

def plot_glucose_rates(plot_data, y):
    age_groups = make_age_bands(plot_data["Age"])

    glucose_groups = pd.cut(
        plot_data["Glucose"],
        bins=[0, 100, 126, 160, np.inf],
        labels=GLUCOSE_BANDS,
        right=False
    )

    grouped = y.groupby(
        [age_groups, glucose_groups],
        observed=True
    )

    rates = (
        grouped.mean()
        .unstack()
        .reindex(
            index=AGE_BANDS,
            columns=GLUCOSE_BANDS
        )
    )

    counts = (
        grouped.size()
        .unstack()
        .reindex(
            index=AGE_BANDS,
            columns=GLUCOSE_BANDS
        )
        .fillna(0)
        .astype(int)
    )

    grouped_chart(
        rates * 100,
        "Positive outcomes by glucose band (mg/dL)",
        "Positive rate",
        "glucose"
    )

    return {
        "positive_rates": rates.to_dict(orient="index"),
        "group_counts": counts.to_dict(orient="index")
    }


# ============================================================
# 21. Confusion matrix panels
# ============================================================

def plot_confusion_matrices(model_results, split_name):
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(14, 3.8),
        layout="constrained"
    )

    matrices = {}

    for name, result in model_results.items():
        scores = result["test"]

        matrices[name] = np.array([
            [scores["TN"], scores["FP"]],
            [scores["FN"], scores["TP"]]
        ])

    # Common colour scale within each split
    maximum = max(
        matrix.max()
        for matrix in matrices.values()
    )

    for ax, (name, matrix) in zip(
        axes,
        matrices.items()
    ):
        ax.imshow(
            matrix,
            cmap="Greys",
            vmin=0,
            vmax=maximum,
            interpolation="nearest"
        )

        for (row, column), value in np.ndenumerate(matrix):
            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=15,
                color="white" if value > 0.55 * maximum else "black"
            )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)

    fig.suptitle(
        f"Confusion matrices — {split_name.replace('_', '/')}",
        fontsize=13,
        fontweight="bold"
    )

    save_plot(fig, f"confusion_{split_name}")


# ============================================================
# 22. Feature ranking panels
# ============================================================

def plot_feature_ranks(model_results, split_name):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 11),
        layout="constrained"
    )

    for ax, (name, result) in zip(
        axes.flat,
        model_results.items()
    ):
        ranking = list(reversed(result["feature_ranks"]))

        feature_names = [
            item["feature"] for item in ranking
        ]

        values = [
            item["importance"] for item in ranking
        ]

        ax.barh(
            feature_names,
            values,
            color="#555555",
            edgecolor="#333333",
            linewidth=0.4
        )

        ax.set_title(name)

        if name.startswith("RF"):
            ax.set_xlabel("Mean decrease in impurity")
        else:
            ax.set_xlabel("Normalised gain")

        ax.tick_params(axis="y", labelsize=9)

    fig.suptitle(
        f"Feature rankings — {split_name.replace('_', '/')}",
        fontsize=13,
        fontweight="bold"
    )

    save_plot(fig, f"ranks_{split_name}")


# ============================================================
# 23. Staged model probabilities
# ============================================================

def staged_probabilities(model, X_transformed):
    if isinstance(model, RandomForestClassifier):
        cumulative_probability = np.zeros(
            len(X_transformed),
            dtype=float
        )

        for tree_number, tree in enumerate(
            model.estimators_,
            start=1
        ):
            cumulative_probability += (
                tree.predict_proba(X_transformed)[:, 1]
            )

            yield cumulative_probability / tree_number

    elif isinstance(model, XGBClassifier):
        rounds = model.get_booster().num_boosted_rounds()

        for round_number in range(1, rounds + 1):
            yield model.predict_proba(
                X_transformed,
                iteration_range=(0, round_number)
            )[:, 1].astype(float)

    else:
        raise TypeError(
            "Unsupported model for staged probabilities."
        )


# ============================================================
# 24. Training and curve-holdout histories
# ============================================================

def calculate_history(
    pipeline,
    X_pool,
    y_pool,
    X_curve,
    y_curve
):
    # Reuse the fitted preprocessing without refitting it
    preprocessing = pipeline[:-1]
    classifier = pipeline.named_steps["model"]

    transformed_pool = preprocessing.transform(X_pool)
    transformed_curve = preprocessing.transform(X_curve)

    history = {}

    for part, matrix, actual in [
        ("Training", transformed_pool, y_pool),
        ("Curve holdout", transformed_curve, y_curve)
    ]:
        losses = []
        accuracies = []

        for probability in staged_probabilities(
            classifier,
            matrix
        ):
            prediction = (
                probability >= THRESHOLD
            ).astype(int)

            losses.append(
                log_loss(
                    actual,
                    probability,
                    labels=[0, 1]
                )
            )

            accuracies.append(
                accuracy_score(actual, prediction)
            )

        history[part] = {
            "log_loss": losses,
            "accuracy": accuracies
        }

    return history


# ============================================================
# 25. Training and validation curves
# ============================================================

def plot_model_curves(model_results, split_name):
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 7),
        layout="constrained"
    )

    for j, (name, result) in enumerate(model_results.items()):
        history = result["history"]

        number_of_steps = len(
            history["Training"]["log_loss"]
        )

        steps = np.arange(1, number_of_steps + 1)

        ticks = sorted(set([
            1,
            max(1, number_of_steps // 4),
            max(1, number_of_steps // 2),
            max(1, 3 * number_of_steps // 4),
            number_of_steps
        ]))

        padding = max(1, number_of_steps * 0.04)

        xlabel = (
            "Trees"
            if name.startswith("RF")
            else "Boosting rounds"
        )

        for row, (metric, ylabel) in enumerate([
            ("log_loss", "Log loss"),
            ("accuracy", "Accuracy")
        ]):
            ax = axes[row, j]

            ax.plot(
                steps,
                history["Training"][metric],
                color="#222222",
                linewidth=1.5,
                linestyle="-",
                label="Training"
            )

            ax.plot(
                steps,
                history["Curve holdout"][metric],
                color="#777777",
                linewidth=1.5,
                linestyle="--",
                label="Curve holdout"
            )

            ax.set_xticks(ticks)

            ax.set_xlim(
                1 - padding,
                number_of_steps + padding
            )

            ax.margins(y=0.10)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

            if row == 0:
                ax.set_title(name)

    outside_legend(fig, axes[0, 0], columns=2)

    fig.suptitle(
        f"Model curves — {split_name.replace('_', '/')}",
        fontsize=13,
        fontweight="bold"
    )

    save_plot(fig, f"curves_{split_name}")


# ============================================================
# 26. Age-specific test mistakes
# ============================================================

def analyse_test_mistakes(pipeline, X_test, y_test):
    probability = (
        pipeline.predict_proba(X_test)[:, 1]
        .astype(float)
    )

    prediction = (probability >= THRESHOLD).astype(int)

    # Use cleaned ages before imputation
    cleaned_age = X_test["Age"].where(
        X_test["Age"].between(18, 100)
    )

    age_band = make_age_bands(cleaned_age)

    predictions = pd.DataFrame(
        {
            "cleaned_age": cleaned_age,
            "age_band": age_band,
            "actual": y_test,
            "predicted": prediction,
            "probability": probability
        },
        index=X_test.index
    )

    predictions["mistake"] = (
        predictions["actual"] != predictions["predicted"]
    )

    predictions["error_type"] = np.select(
        [
            (
                predictions["actual"].eq(0)
                & predictions["predicted"].eq(1)
            ),
            (
                predictions["actual"].eq(1)
                & predictions["predicted"].eq(0)
            )
        ],
        ["FP", "FN"],
        default="Correct"
    )

    age_summary = {}

    for band in AGE_BANDS:
        subset = predictions.loc[
            predictions["age_band"] == band
        ]

        total = len(subset)

        tn = int((
            subset["actual"].eq(0)
            & subset["predicted"].eq(0)
        ).sum())

        fp = int((
            subset["actual"].eq(0)
            & subset["predicted"].eq(1)
        ).sum())

        fn = int((
            subset["actual"].eq(1)
            & subset["predicted"].eq(0)
        ).sum())

        tp = int((
            subset["actual"].eq(1)
            & subset["predicted"].eq(1)
        ).sum())

        mistakes = fp + fn

        age_summary[band] = {
            "rows": total,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "mistakes": mistakes,
            "error_rate": (
                mistakes / total
                if total > 0
                else np.nan
            )
        }

    individual_mistakes = (
        predictions.loc[predictions["mistake"]]
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "age_bands": age_summary,
        "total_mistakes": int(predictions["mistake"].sum()),
        "individual_mistakes": individual_mistakes
    }


# ============================================================
# 27. Grouped mistake plot
# ============================================================

def plot_grouped_mistakes(all_results):
    chart_data = pd.DataFrame(index=AGE_BANDS)

    for split_name, result in all_results.items():
        selected = result["selected_model"]
        age_summary = result["mistake_analysis"]["age_bands"]

        column = (
            f"{split_name.replace('_', '/')} "
            f"{selected}"
        )

        chart_data[column] = [
            age_summary[band]["error_rate"] * 100
            for band in AGE_BANDS
        ]

    grouped_chart(
        chart_data,
        "Test mistakes by cleaned age",
        "Error rate",
        "mistakes"
    )


# ============================================================
# 28. Run one complete experiment
# ============================================================

def run_experiment(X, y, split_name, test_size):
    print(f"\nRunning split {split_name.replace('_', '/')}")

    # Outer stratified split
    train_indices, test_indices = stratified_split(
        X.index,
        y,
        test_size
    )

    # Separate curve holdout from the training side
    pool_indices, curve_indices = stratified_split(
        train_indices,
        y,
        CURVE_HOLDOUT
    )

    # Verify partition separation
    assert set(pool_indices).isdisjoint(curve_indices)
    assert set(pool_indices).isdisjoint(test_indices)
    assert set(curve_indices).isdisjoint(test_indices)

    assert (
        len(pool_indices)
        + len(curve_indices)
        + len(test_indices)
        == len(X)
    )

    X_pool = X.loc[pool_indices]
    y_pool = y.loc[pool_indices]

    X_curve = X.loc[curve_indices]
    y_curve = y.loc[curve_indices]

    X_test = X.loc[test_indices]
    y_test = y.loc[test_indices]

    print(f"Search pool: {len(X_pool)}")
    print(f"Curve holdout: {len(X_curve)}")
    print(f"Test set: {len(X_test)}")

    results = {
        "partitions": {
            "outer_training": partition_summary(
                train_indices, y
            ),
            "search_pool": partition_summary(
                pool_indices, y
            ),
            "curve_holdout": partition_summary(
                curve_indices, y
            ),
            "test": partition_summary(
                test_indices, y
            )
        },

        "cv_folds": get_fold_membership(
            X_pool,
            y_pool
        ),

        "grid_search": {},
        "models": {}
    }

    fitted_models = {}

    # Default and GridSearchCV-tuned pipelines
    for family in ["RF", "XGB"]:
        print(f"Fitting default {family}")

        default_pipeline = make_pipeline(family)

        fit_with_fixed_imputation(
            default_pipeline,
            X_pool,
            y_pool
        )

        check_imputation_rounds(default_pipeline)

        fitted_models[f"{family} default"] = default_pipeline

        print(f"Running GridSearchCV for {family}")

        tuned_pipeline, grid_summary = run_grid_search(
            family,
            X_pool,
            y_pool
        )

        fitted_models[f"{family} tuned"] = tuned_pipeline
        results["grid_search"][family] = grid_summary

    # Evaluate curve holdouts first
    for name, pipeline in fitted_models.items():
        curve_probability = (
            pipeline.predict_proba(X_curve)[:, 1]
            .astype(float)
        )

        curve_metrics = calculate_metrics(
            y_curve,
            curve_probability
        )

        results["models"][name] = {
            "curve": curve_metrics,
            "parameters": extract_parameters(pipeline),
            "feature_ranks": extract_feature_ranks(pipeline),
            "imputation_rounds": check_imputation_rounds(pipeline)
        }

    # Select the model for mistake analysis using curve rows
    selected_model = max(
        results["models"],
        key=lambda name: (
            results["models"][name]["curve"]["PR_AUC"],
            results["models"][name]["curve"]["specificity"]
        )
    )

    results["selected_model"] = selected_model

    results["selection_rule"] = (
        "Highest curve-holdout average precision, "
        "with specificity as the tie-breaker."
    )

    print(f"Curve-selected model: {selected_model}")

    # Evaluate all four models on the untouched test rows
    for name, pipeline in fitted_models.items():
        test_probability = (
            pipeline.predict_proba(X_test)[:, 1]
            .astype(float)
        )

        test_metrics = calculate_metrics(
            y_test,
            test_probability
        )

        results["models"][name]["test"] = test_metrics

        results["models"][name]["history"] = calculate_history(
            pipeline,
            X_pool,
            y_pool,
            X_curve,
            y_curve
        )

        print(
            f"{name} | "
            f"PR AUC = {test_metrics['PR_AUC']:.4f} | "
            f"Specificity = {test_metrics['specificity']:.4f}"
        )

    # Analyse mistakes using the curve-selected model
    results["mistake_analysis"] = analyse_test_mistakes(
        fitted_models[selected_model],
        X_test,
        y_test
    )

    selected_scores = results["models"][selected_model]["test"]

    assert (
        results["mistake_analysis"]["total_mistakes"]
        == selected_scores["FP"] + selected_scores["FN"]
    )

    # Produce the model figures
    plot_confusion_matrices(
        results["models"],
        split_name
    )

    plot_feature_ranks(
        results["models"],
        split_name
    )

    plot_model_curves(
        results["models"],
        split_name
    )

    return results


# ============================================================
# 29. Strict JSON serialisation
# ============================================================

def make_json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, (pd.Series, pd.Index)):
        return make_json_safe(value.tolist())

    if isinstance(value, Path):
        if value.is_absolute():
            return relative_path(value)
        return value.as_posix()

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def write_summary(summary):
    safe_summary = make_json_safe(summary)

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            safe_summary,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    # Validate strict JSON after writing
    def reject_nonfinite(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    with SUMMARY_FILE.open("r", encoding="utf-8") as file:
        json.load(
            file,
            parse_constant=reject_nonfinite
        )


# ============================================================
# 30. Main program
# ============================================================

def main():
    print("Reading original workbook...")
    print(relative_path(DATA_FILE))

    data, audit = load_and_clean_data()

    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    # Separate masked copy for exploratory plots and auditing
    plot_data = DomainMasker().fit_transform(X)

    audit["missing_after_domain_masking"] = (
        plot_data.isna()
        .sum()
        .to_dict()
    )

    audit["missing_percentages"] = (
        plot_data.isna()
        .mean()
        .mul(100)
        .to_dict()
    )

    audit["total_missing_after_domain_masking"] = int(
        plot_data.isna().sum().sum()
    )

    print("\nCleaning audit")

    print(
        "Original rows:",
        audit["original_rows"]
    )

    print(
        "Raw gap markers:",
        audit["raw_gap_marker_count"]
    )

    print(
        "Successfully repaired feature strings:",
        audit["successfully_repaired_feature_strings"]
    )

    print(
        "Successfully repaired outcome strings:",
        audit["successfully_repaired_outcome_strings"]
    )

    print(
        "Exact duplicates removed:",
        audit["exact_duplicates_removed"]
    )

    print(
        "Retained rows:",
        audit["retained_rows"]
    )

    print(
        "Remaining missing measurements:",
        audit["total_missing_after_domain_masking"]
    )

    # Initialise the results summary
    summary = {
        "configuration": {
            "input_workbook": relative_path(DATA_FILE),
            "seed": SEED,
            "test_fractions": SPLITS,
            "curve_holdout_fraction": CURVE_HOLDOUT,
            "cv_method": "StratifiedKFold",
            "cv_folds": N_FOLDS,
            "cv_shuffle": True,
            "grid_search": "GridSearchCV",

            "pipeline_steps": [
                "DomainMasker",
                "MissingFlagAdder",
                "IterativeImputer",
                "StandardScaler",
                "Classifier"
            ],

            "imputation_estimator": "BayesianRidge",
            "imputation_rounds": IMPUTATION_ROUNDS,
            "imputation_tolerance": 0,
            "zero_as_missing": ZERO_AS_MISSING,
            "valid_age_range": [18, 100],
            "missing_age_label": MISSING_AGE_LABEL,
            "classification_threshold": THRESHOLD,
            "PR_AUC_definition": "Average precision",

            "grid_selection":
                "Mean CV PR AUC, then specificity",

            "model_selection":
                "Curve PR AUC, then specificity",

            "class_weighting": False,
            "sample_weighting": False,
            "n_jobs": 1,
            "xgboost_nthread": 1,
            "xgboost_eval_metric": "logloss",
            "plot_dpi": DPI,
            "colourmap": "Greys"
        },

        "cleaning_audit": audit,
        "exploratory_analysis": {},
        "splits": {}
    }

    # Exploratory figures
    print("\nCreating exploratory plots...")

    plot_class_distribution(y)

    summary["exploratory_analysis"]["medians_by_outcome"] = (
        plot_histograms(plot_data, y)
    )

    summary["exploratory_analysis"]["kendall_tau"] = (
        plot_kendall(plot_data, y)
    )

    summary["exploratory_analysis"]["glucose_by_age"] = (
        plot_glucose_rates(plot_data, y)
    )

    # Run both outer experiments
    for split_name, test_size in SPLITS.items():
        summary["splits"][split_name] = run_experiment(
            X,
            y,
            split_name,
            test_size
        )

    # Calculate the permitted overlap between test sets
    test_81 = set(
        summary["splits"]["81_19"]
        ["partitions"]["test"]["excel_rows"]
    )

    test_66 = set(
        summary["splits"]["66_34"]
        ["partitions"]["test"]["excel_rows"]
    )

    shared_rows = sorted(
        test_81.intersection(test_66)
    )

    summary["test_overlap"] = {
        "shared_test_count": len(shared_rows),
        "shared_excel_rows": shared_rows
    }

    # Grouped mistakes for curve-selected models
    plot_grouped_mistakes(summary["splits"])

    # Record plot filenames using relative paths
    summary["plot_files"] = sorted(
        relative_path(path)
        for path in PLOTS_DIR.glob("*.png")
    )

    # Write and validate strict JSON
    write_summary(summary)

    print("\nCompleted successfully.")
    print(f"Plots saved in: {relative_path(PLOTS_DIR)}")
    print(f"Summary saved in: {relative_path(SUMMARY_FILE)}")
    print(f"Shared test rows: {len(shared_rows)}")


if __name__ == "__main__":
    main()