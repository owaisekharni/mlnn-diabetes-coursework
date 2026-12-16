#!/usr/bin/env python3
"""MLNN diabetes study: cleaning, preprocessing, Random Forest vs XGBoost, error analysis, pictures.

Run:  python run_models.py

The script looks for MLNN_assignment_data_2026A.xlsx in a folder called data, first beside this
file and then one level above it. results_summary.json and test_scores.csv are written beside
this script, and all the PNG pictures go into a folder called plots next to it.
"""
import json
import shutil
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
import matplotlib
matplotlib.use("Agg")                                  # draw to files only, no window needed
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from joblib import Memory

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score,
                             balanced_accuracy_score, precision_score, f1_score,
                             matthews_corrcoef, log_loss, confusion_matrix)
from xgboost import XGBClassifier

# ----------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT = HERE                                             # results_summary.json and test_scores.csv go here
PLOTS = HERE / "plots"                                 # all pictures go here
WORKBOOK_PATTERN = "*MLNN_assignment_data*.xlsx"

SEED = 661
SPLITS = {"81/19": 0.19, "66/34": 0.34}                # test fraction of each stratified split
CURVE_FRACTION = 0.20                                  # share of each training side held back for curves
PRIMARY = "average_precision"                          # PR AUC: grid refit metric and model pick metric
THRESHOLD = 0.5

NAMES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
         "Insulin", "BMI", "PedigreeFunc", "Age", "Outcome"]
FEATURES = NAMES[:-1]
FLAG_COLS = [f"{c}_was_missing" for c in FEATURES]
HEADER_STEMS = ["pregnan", "gluc", "blood", "skin", "insulin", "bmi", "pedigree", "age", "outcome"]
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ERR_COLS = ["Glucose", "BMI", "Age", "Insulin", "BloodPressure", "PedigreeFunc"]

TEXT_MARKERS = {"?", "n/a", "na", "none", "null", "missing", "nan", "-999"}
OUTCOME_MAP = {"0": 0, "1": 1, "false": 0, "true": 1, "negative": 0, "neg": 0,
               "no": 0, "yes": 1, "pos": 1, "positive": 1}

GRIDS = {
    "RF": {"model__n_estimators": [100, 300],
           "model__max_depth": [None, 5, 10],
           "model__min_samples_leaf": [1, 3, 5],
           "model__max_features": ["sqrt", 0.5]},
    "XGB": {"model__n_estimators": [100, 300],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__min_child_weight": [1, 5]},
}
SCORING = {"average_precision": "average_precision", "roc_auc": "roc_auc",
           "balanced_accuracy": "balanced_accuracy"}

SAVED_FIGURES = []


# ----------------------------------------------------------------------------------------
# 1. Finding and reading the workbook
# ----------------------------------------------------------------------------------------
def find_workbook():
    folders = [HERE / "data", HERE.parent / "data"]
    for folder in folders:
        if folder.is_dir():
            hits = [p for p in sorted(folder.glob(WORKBOOK_PATTERN)) if not p.name.startswith("~$")]
            if hits:
                if len(hits) > 1:
                    print(f"Several workbooks found in {folder.name}; using {hits[0].name}")
                return hits[0]
    raise FileNotFoundError(f"No workbook matching {WORKBOOK_PATTERN} in a folder called data, "
                            "either next to run_models.py or one level above it")


def read_sheet(path):
    """Cell values exactly as stored: a truly empty cell is None, text stays text."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Data"] if "Data" in wb.sheetnames else wb.worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    for i, r in enumerate(rows):                       # header row = first row with every column filled
        if sum(c is not None for c in r[:len(NAMES)]) == len(NAMES):
            head = i
            break
    else:
        raise ValueError("Could not find a header row with all nine columns")
    header = [str(c).strip().lower() for c in rows[head][:len(NAMES)]]
    for stem, h in zip(HEADER_STEMS, header):
        if stem not in h:
            raise ValueError(f"Unexpected header '{h}', expected something containing '{stem}'")
    body = [r[:len(NAMES)] for r in rows[head + 1:] if any(c is not None for c in r[:len(NAMES)])]
    return body


def read_cell(v):
    """One cell in, (number, kind, token) out. The kind keeps blank cells and text markers apart.

    kind is one of: number, recovered (text with a usable number), marker (text or sentinel that
    means missing), blank (nothing in the cell), unreadable (text we could not interpret).
    """
    if v is None:
        return np.nan, "blank", None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if v == -999:
            return np.nan, "marker", "-999"
        return float(v), "number", None
    low = str(v).strip().strip('"').strip().lower()
    if low == "":
        return np.nan, "blank", None
    if low in TEXT_MARKERS:
        return np.nan, "marker", low
    if low == "zero":
        return 0.0, "recovered", None
    m = re.match(r"^-?\d+(?:[.,]\d+)?", low)           # drops units and quotes, accepts comma decimals
    if m:
        return float(m.group().replace(",", ".")), "recovered", None
    return np.nan, "unreadable", low


def read_outcome(v):
    if v is None:
        return None, "blank"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        key, kind = str(int(v)) if float(v) in (0.0, 1.0) else "?", "number"
    else:
        key, kind = str(v).strip().strip('"').strip().lower(), "recovered"
    code = OUTCOME_MAP.get(key)
    return (code, kind) if code is not None else (None, "unreadable")


def load_data():
    path = find_workbook()
    print(f"Workbook: {path.parent.name}/{path.name}")
    raw = pd.DataFrame(read_sheet(path), columns=NAMES, dtype=object)

    values = pd.DataFrame(np.nan, index=raw.index, columns=FEATURES)
    cleaning = {c: {"recovered_text": 0, "text_markers": Counter(), "blank_cells": 0, "unreadable_text": 0}
                for c in NAMES}
    for c in FEATURES:
        for i, v in raw[c].items():
            num, kind, token = read_cell(v)
            values.at[i, c] = num
            if kind == "recovered":
                cleaning[c]["recovered_text"] += 1
            elif kind == "marker":
                cleaning[c]["text_markers"][token] += 1
            elif kind == "blank":
                cleaning[c]["blank_cells"] += 1
            elif kind == "unreadable":
                cleaning[c]["unreadable_text"] += 1

    outcome = []
    for v in raw["Outcome"]:
        code, kind = read_outcome(v)
        outcome.append(code)
        if kind == "recovered":
            cleaning["Outcome"]["recovered_text"] += 1
        elif kind == "blank":
            cleaning["Outcome"]["blank_cells"] += 1
        elif kind == "unreadable":
            cleaning["Outcome"]["unreadable_text"] += 1
    if any(c is None for c in outcome):
        raise ValueError("Some outcome cells are blank or unreadable; the target cannot be missing")

    repeated = raw.duplicated(keep="first").to_numpy()   # exact repeats, judged on the stored values
    X = values.loc[~repeated].reset_index(drop=True)
    y = pd.Series(np.array(outcome)[~repeated], name="Outcome").astype(int)

    report = {
        "rows_in_sheet": int(len(raw)), "exact_repeats_removed": int(repeated.sum()),
        "rows_used": int(len(X)),
        "counted_before_removing_repeats": {
            c: {"recovered_text": d["recovered_text"], "text_markers": dict(d["text_markers"]),
                "text_markers_total": int(sum(d["text_markers"].values())),
                "blank_cells": d["blank_cells"], "unreadable_text": d["unreadable_text"]}
            for c, d in cleaning.items()},
    }
    report["totals"] = {
        "recovered_text": sum(d["recovered_text"] for d in cleaning.values()),
        "text_markers": int(sum(sum(d["text_markers"].values()) for d in cleaning.values())),
        "blank_cells": sum(d["blank_cells"] for d in cleaning.values()),
        "unreadable_text": sum(d["unreadable_text"] for d in cleaning.values())}
    t = report["totals"]
    print(f"Sheet rows {len(raw)} | exact repeats removed {int(repeated.sum())} | rows used {len(X)}")
    print(f"Text recovered {t['recovered_text']} | text markers {t['text_markers']} | "
          f"blank cells {t['blank_cells']} | unreadable text {t['unreadable_text']}")
    print(f"Positives: {int(y.sum())} ({y.mean():.1%})")
    return X, y, report


# ----------------------------------------------------------------------------------------
# 2. Preprocessing pipeline: mask, flags, iterative imputation, standard scaling
# ----------------------------------------------------------------------------------------
class ClinicalMask(BaseEstimator, TransformerMixin):
    """Fixed rule, nothing learned: impossible zeros and impossible ages become missing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in ZERO_IS_MISSING:
            X.loc[X[c] <= 0, c] = np.nan
        X.loc[(X["Age"] < 18) | (X["Age"] > 100), "Age"] = np.nan
        return X


class AddMissingFlags(BaseEstimator, TransformerMixin):
    """Fixed rule, nothing learned: one 0/1 column per measurement saying it was missing.

    This step runs after the mask and before the imputer, for all eight columns, so the flag
    columns are the same in every fold.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in FEATURES:
            X[f"{c}_was_missing"] = X[c].isna().astype(float)
        return X


def make_pipe(model, memory):
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("impute", IterativeImputer(estimator=BayesianRidge(), max_iter=20, random_state=SEED)),
            ("scale", StandardScaler())]), FEATURES),
        ("flag", "passthrough", FLAG_COLS),                        # flags already made, kept as 0 or 1
    ])
    return Pipeline([("mask", ClinicalMask()), ("flags", AddMissingFlags()),
                     ("prep", prep), ("model", model)], memory=memory)


def new_rf():
    return RandomForestClassifier(n_jobs=1, random_state=SEED)


def new_xgb():
    return XGBClassifier(eval_metric="logloss", n_jobs=1, nthread=1, random_state=SEED)


# ----------------------------------------------------------------------------------------
# 3. Splits, curve slices, fits, model pick, test scores
# ----------------------------------------------------------------------------------------
def make_splits(X, y):
    S = {}
    for label, test_size in SPLITS.items():
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
        Xfit, Xcur, yfit, ycur = train_test_split(Xtr, ytr, test_size=CURVE_FRACTION,
                                                  stratify=ytr, random_state=SEED)
        S[label] = dict(Xfit=Xfit, yfit=yfit, Xcur=Xcur, ycur=ycur, Xte=Xte, yte=yte)
        assert not (set(Xfit.index) & set(Xcur.index)) and not (set(Xtr.index) & set(Xte.index))
        print(f"{label}: fit {len(Xfit)} | curve slice {len(Xcur)} | test {len(Xte)}")
    a, b = S["81/19"], S["66/34"]
    a_test, b_test = set(a["Xte"].index), set(b["Xte"].index)
    a_train = set(a["Xfit"].index) | set(a["Xcur"].index)
    b_train = set(b["Xfit"].index) | set(b["Xcur"].index)
    overlap = {"test_in_both": len(a_test & b_test),
               "81/19_test_rows_in_66/34_train": len(a_test & b_train),
               "66/34_test_rows_in_81/19_train": len(b_test & a_train)}
    print("Overlap of the two splits:", overlap)
    return S, overlap


def fit_candidates(S, memory):
    cands, searches = {}, {}
    for label, d in S.items():
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cands[label], searches[label] = {}, {}
        for fam, factory in [("RF", new_rf), ("XGB", new_xgb)]:
            cands[label][f"{fam} default"] = make_pipe(factory(), memory).fit(d["Xfit"], d["yfit"])
            gs = GridSearchCV(make_pipe(factory(), memory), GRIDS[fam], scoring=SCORING,
                              refit=PRIMARY, cv=cv, n_jobs=1)          # unweighted, one job
            gs.fit(d["Xfit"], d["yfit"])
            cands[label][f"{fam} grid"] = gs.best_estimator_
            searches[label][fam] = gs
            i = gs.best_index_
            best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
            print(f"{label} {fam}: {len(gs.cv_results_['params'])} settings | best CV PR AUC "
                  f"{gs.cv_results_['mean_test_average_precision'][i]:.3f} | {best}")
    return cands, searches


def proba(pipe, Xd):
    return pipe.predict_proba(Xd)[:, 1]


def pick_models(S, cands):
    """Choose the error analysis model on the curve slice only. Test rows are not touched here."""
    selection = {}
    for label, d in S.items():
        slice_pr = {name: average_precision_score(d["ycur"], proba(p, d["Xcur"]))
                    for name, p in cands[label].items()}
        chosen = max(slice_pr, key=slice_pr.get)
        selection[label] = dict(chosen=chosen, criterion="PR AUC on the curve slice", slice_pr_auc=slice_pr)
        print(f"{label}: " + " | ".join(f"{k} {v:.3f}" for k, v in slice_pr.items()) + f"  ->  {chosen}")
    return selection


def full_scores(y_true, p, thr=THRESHOLD):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y_true, p),
        "roc_auc": roc_auc_score(y_true, p),
        "specificity": tn / (tn + fp),
        "recall": tp / (tp + fn),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred),
        "log_loss": log_loss(y_true, p),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def score_test(S, cands):
    return {label: {name: full_scores(d["yte"], proba(p, d["Xte"])) for name, p in cands[label].items()}
            for label, d in S.items()}


def score_table(test_scores):
    rows = []
    for label, models in test_scores.items():
        for name, sc in models.items():
            rows.append({"split": label, "model": name,
                         **{k: round(v, 3) for k, v in sc.items() if k != "confusion"},
                         **{k.upper(): v for k, v in sc["confusion"].items()}})
    return pd.DataFrame(rows)


def run_checks(S, cands):
    for label, d in S.items():
        imp = cands[label]["RF default"].named_steps["prep"].named_transformers_["num"].named_steps["impute"]
        fit_means = ClinicalMask().transform(d["Xfit"]).mean().values
        assert np.allclose(imp.initial_imputer_.statistics_, fit_means)      # fitted on the fit side only
        assert not (set(d["Xcur"].index) & set(d["Xte"].index))
        assert not (set(d["Xfit"].index) & set(d["Xcur"].index))
        steps = [n for n, _ in cands[label]["RF default"].steps]
        assert steps == ["mask", "flags", "prep", "model"]                   # flags come before the imputer
        print(f"{label}: imputer used {imp.n_iter_} of 20 iterations; fit, curve slice and test rows are disjoint")


# ----------------------------------------------------------------------------------------
# 4. Pictures (grey scale, legends outside the plot area)
# ----------------------------------------------------------------------------------------
GD, GM, GRIDC = "#222222", "#777777", "#E6E6E6"
GREYS = plt.get_cmap("Greys")


def setup_style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GD, "axes.labelcolor": GD,
                         "xtick.color": GD, "ytick.color": GD, "text.color": GD,
                         "legend.frameon": False})


def tidy(ax, grid="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)


def ink_on(v):                                         # readable text colour on a grey of darkness v
    return "white" if v > 0.5 else GD


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    SAVED_FIGURES.append(f"plots/{name}")


def fname(s):
    return s.replace("/", "-").replace(" ", "_")


def plot_class_counts(y):
    counts = y.value_counts().sort_index()
    total = int(counts.sum())
    shades = [0.22, 0.78]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    bars = ax.bar(["Negative (0)", "Positive (1)"], counts.values, color=[GREYS(v) for v in shades],
                  edgecolor=GD, lw=0.8, width=0.55)
    ax.axhline(counts.max(), color=GD, ls="--", lw=1.2)
    for b, v, n in zip(bars, shades, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, n - total * 0.02, f"{n}\n{n / total:.1%}",
                ha="center", va="top", color=ink_on(v), fontsize=11)
    ax.set_ylabel("Records")
    ax.set_ylim(0, counts.max() * 1.1)
    ax.set_title(f"Class counts, {total} records after removing exact repeats", loc="left")
    tidy(ax)
    fig.legend([Line2D([0], [0], color=GD, ls="--", lw=1.2)],
               [f"Majority baseline: always predict Negative = {counts.max() / total:.1%} accuracy"],
               loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "class_counts.png")


def plot_histograms(Xm, y):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    halo = [pe.withStroke(linewidth=3.6, foreground="white")]
    for ax, f in zip(axes.ravel(), FEATURES):
        v = Xm[f]
        ok = v.notna()
        lo, hi = v[ok].min(), v[ok].max()
        bins = np.arange(lo - 0.5, hi + 1.5, 1) if f == "Pregnancies" else np.linspace(lo, hi, 21)
        neg, pos = v[ok & (y == 0)], v[ok & (y == 1)]
        ax.hist(neg, bins=bins, density=True, color=GREYS(0.25), edgecolor=GREYS(0.55), lw=0.5)
        ax.hist(pos, bins=bins, density=True, color=GREYS(0.8), alpha=0.65, edgecolor=GD, lw=0.5)
        ax.axvline(neg.median(), color=GD, lw=1.7, ls="-", path_effects=halo)
        ax.axvline(pos.median(), color="black", lw=1.7, ls="--", path_effects=halo)
        ax.set_title(f"{f}  (missing: {int((~ok).sum())})", loc="left", fontsize=9)
        ax.set_yticks([])
        tidy(ax, grid=None)
    for ax in axes[:, 0]:
        ax.set_ylabel("Density")
    fig.legend([Patch(facecolor=GREYS(0.25), edgecolor=GREYS(0.55)),
                Patch(facecolor=GREYS(0.8), alpha=0.65, edgecolor=GD),
                Line2D([0], [0], color=GD, lw=1.7, ls="-"), Line2D([0], [0], color="black", lw=1.7, ls="--")],
               ["Negative outcome", "Positive outcome", "Median, negative", "Median, positive"],
               loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "outcome_histograms.png")


def plot_kendall(Xm, y):
    tau = Xm.assign(Outcome=y).corr(method="kendall")          # pairwise complete, blanks ignored
    labels = list(tau.columns)
    n = len(labels)
    low = np.tril(np.ones((n, n), bool), k=-1)
    vmax = float(np.ceil(np.abs(tau.values[low]).max() * 10) / 10)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(np.where(low, np.abs(tau.values), np.nan), cmap="Greys", vmin=0, vmax=vmax)
    assert im.cmap.name == "Greys"                             # matplotlib's built in Greys map
    for i in range(n):
        for j in range(n):
            if low[i, j]:
                val = 0.0 if abs(tau.values[i, j]) < 0.005 else tau.values[i, j]
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8,
                        color=ink_on(abs(tau.values[i, j]) / vmax))
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Strength, |Kendall tau| (signed value printed in each cell)")
    cb.outline.set_visible(False)
    ax.set_title("Kendall rank correlation, clinically masked copy", loc="left")
    fig.tight_layout()
    save(fig, "kendall_heatmap.png")


def plot_positive_rates(Xm, y):
    g_labels = ["<100", "100-124", "125-149", "150+"]
    a_labels = ["18-29", "30-39", "40-49", "50+"]
    gb = pd.cut(Xm["Glucose"], [0, 100, 125, 150, np.inf], right=False, labels=g_labels)
    ab = pd.cut(Xm["Age"], [18, 30, 40, 50, 101], right=False, labels=a_labels)
    d = pd.DataFrame({"g": gb, "a": ab, "y": y}).dropna()
    cell = d.groupby(["g", "a"], observed=False)["y"].agg(["mean", "size"])
    age_shades = [0.2, 0.42, 0.64, 0.88]
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    w = 0.19
    for gi, g in enumerate(g_labels):
        for ai, a in enumerate(a_labels):
            m, nn = cell.loc[(g, a), "mean"], int(cell.loc[(g, a), "size"])
            x = gi + (ai - 1.5) * w
            if nn == 0:
                ax.text(x, 0.01, "0", ha="center", va="bottom", fontsize=7)
            else:
                ax.bar(x, m, width=w * 0.92, color=GREYS(age_shades[ai]), edgecolor=GD, lw=0.7)
                if nn < 10:                                    # hatch in a colour that shows on this shade
                    ax.bar(x, m, width=w * 0.92, fill=False, lw=0, hatch="////",
                           edgecolor="white" if age_shades[ai] > 0.5 else GD)
                    ax.bar(x, m, width=w * 0.92, fill=False, edgecolor=GD, lw=0.7)
                ax.text(x, m + 0.015, f"{m:.0%}", ha="center", va="bottom", fontsize=8)
            ax.text(x, -0.035, str(nn), ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
    ax.axhline(y.mean(), color=GD, ls="--", lw=1.1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(g_labels)
    ax.tick_params(axis="x", length=0, pad=24)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Glucose band (mg/dL). The small numbers under each bar are the records in it.")
    ax.set_ylabel("Positive rate")
    ax.set_title(f"Positive rate by glucose band and age band ({len(d)} of {len(Xm)} records; "
                 f"{len(Xm) - len(d)} left out for unknown glucose or age)", loc="left")
    tidy(ax)
    fig.legend([Patch(facecolor=GREYS(v), edgecolor=GD) for v in age_shades]
               + [Patch(facecolor="white", edgecolor=GD, hatch="////"), Line2D([0], [0], color=GD, ls="--", lw=1.1)],
               [f"Age {a}" for a in a_labels] + ["Fewer than 10 records", f"All records: {y.mean():.1%} positive"],
               loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "positive_rate_by_glucose_age.png")


def plot_confusions(S, test_scores, selection):
    cm_max = 1.15                                      # keeps the darkest cell off pure black
    tags = [["TN", "FP"], ["FN", "TP"]]
    for label, dd in S.items():
        for name, sc in test_scores[label].items():
            c = sc["confusion"]
            cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
            rowpct = cm / cm.sum(axis=1, keepdims=True)
            fig, ax = plt.subplots(figsize=(3.9, 3.8))
            im = ax.imshow(rowpct, cmap="Greys", vmin=0, vmax=cm_max)
            assert im.cmap.name == "Greys"                     # matplotlib's built in Greys map
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{tags[i][j]}\n{cm[i, j]}\n{rowpct[i, j]:.0%} of actual {i}", ha="center",
                            va="center", fontsize=9, color=ink_on(rowpct[i, j] / cm_max))
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["0", "1"])
            ax.set_yticklabels(["0", "1"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
            ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
            ax.grid(which="minor", color="white", lw=2)
            ax.tick_params(which="both", length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            chosen = "  (error analysis model)" if name == selection[label]["chosen"] else ""
            ax.set_title(f"{label} | {name}{chosen}\ntest rows, n = {len(dd['yte'])}", loc="left", fontsize=9)
            fig.tight_layout()
            save(fig, f"confusion_{fname(label)}_{fname(name)}.png")


def pretty_feature(nm):
    if nm.startswith("flag__"):
        return nm.replace("flag__", "").replace("_was_missing", "") + " (missing flag)"
    return nm.replace("num__", "")


def importance_table(label_cands):
    """Named importances for every fitted model of one split, each scaled to add up to 1."""
    names = [pretty_feature(n) for n in label_cands["RF default"].named_steps["prep"].get_feature_names_out()]
    imps = pd.DataFrame({nm: p[-1].feature_importances_ for nm, p in label_cands.items()}, index=names)
    return imps / imps.sum()


def plot_importances(S, cands, selection):
    for label in S:
        imps = importance_table(cands[label])
        order = imps.mean(axis=1).sort_values(ascending=True).index
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), sharey=True, sharex=True)
        for ax, nm in zip(axes.ravel(), imps.columns):
            vals = imps.loc[order, nm]
            is_flag = ["missing flag" in i for i in order]
            ax.barh(range(len(order)), vals.values, height=0.72, edgecolor=GD, lw=0.6,
                    color=[GREYS(0.15) if f else GREYS(0.8) for f in is_flag])
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order)
            ax.set_title(nm + ("  (error analysis model)" if nm == selection[label]["chosen"] else ""),
                         loc="left", fontsize=10)
            ax.set_xlabel("Share of importance")
            tidy(ax, grid="x")
        fig.suptitle(f"Feature importance | split {label}", x=0.01, ha="left", fontsize=11)
        fig.legend([Patch(facecolor=GREYS(0.8), edgecolor=GD), Patch(facecolor=GREYS(0.15), edgecolor=GD)],
                   ["Measurement", "Missing value flag"], loc="lower center", ncol=2)
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        save(fig, f"feature_importance_{fname(label)}.png")


def staged_pr(pipe, kind, Xa, ya, Xb, yb):
    prep, m = pipe[:-1], pipe[-1]
    Za = np.asarray(prep.transform(Xa), dtype=np.float32)
    Zb = np.asarray(prep.transform(Xb), dtype=np.float32)
    n = m.n_estimators
    out = []
    for Z, yy in [(Za, ya), (Zb, yb)]:
        if kind == "RF":
            per_tree = np.array([t.predict_proba(Z)[:, 1] for t in m.estimators_])
            run = np.cumsum(per_tree, axis=0) / np.arange(1, n + 1)[:, None]
            out.append([average_precision_score(yy, run[k]) for k in range(n)])
        else:
            out.append([average_precision_score(yy, m.predict_proba(Z, iteration_range=(0, k))[:, 1])
                        for k in range(1, n + 1)])
    return np.arange(1, n + 1), np.array(out[0]), np.array(out[1])


def plot_learning_curves(S, cands):
    curves = {}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for r, label in enumerate(S):
        d = S[label]
        for c, (fam, xl) in enumerate([("RF", "Trees"), ("XGB", "Boosting rounds")]):
            k, tr, cu = staged_pr(cands[label][f"{fam} grid"], fam, d["Xfit"], d["yfit"], d["Xcur"], d["ycur"])
            curves[(label, fam)] = (k, tr, cu)
            ax = axes[r, c]
            ax.plot(k, tr, color=GD, lw=1.2, ls="--", marker="o", ms=3.2, mfc="white", mec=GD, mew=0.8,
                    clip_on=False)
            ax.plot(k, cu, color=GM, lw=1.6, marker="o", ms=3.2, mfc=GM, mec=GM, clip_on=False)
            lo, hi = min(tr.min(), cu.min()), max(tr.max(), cu.max())
            pad = 0.08 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)                    # space above and below so no circle is cut off
            ax.set_xlim(1 - 0.04 * k[-1], k[-1] * 1.42)        # space before the first point and after the last
            ends = sorted([(tr[-1], "Fit side"), (cu[-1], "Curve slice")])
            gap = 0.10 * (hi - lo + 2 * pad)
            y0, y1 = ends[0][0], ends[1][0]
            if y1 - y0 < gap:                                  # nudge the two end labels apart
                mid = (y0 + y1) / 2
                y0, y1 = mid - gap / 2, mid + gap / 2
            for yy, (val, txt) in zip((y0, y1), ends):
                ax.text(k[-1] * 1.04, yy, f"{txt} {val:.2f}", va="center", ha="left", fontsize=8, color=GD)
            ax.set_xticks(sorted({1, *np.linspace(0, k[-1], 5).astype(int)[1:]}))
            ax.set_xlabel(xl)
            ax.set_ylabel("PR AUC")
            ax.set_title(f"{'Random forest' if fam == 'RF' else 'XGBoost'} | split {label}", loc="left", fontsize=10)
            tidy(ax)
    fig.legend([Line2D([0], [0], color=GD, lw=1.2, ls="--", marker="o", ms=4, mfc="white", mec=GD, mew=0.8),
                Line2D([0], [0], color=GM, lw=1.6, marker="o", ms=4, mfc=GM, mec=GM)],
               ["Fit side", "Curve slice"], loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "learning_curves.png")
    return curves


def plot_error_groups(S, cands, selection):
    groups = ["TN", "TP", "FP", "FN"]                          # stack order, mistakes on top
    fill = {"TN": 0.12, "TP": 0.42, "FP": 0.22, "FN": 0.95}   # FP is light so its dark stripes show
    hatch = {"TN": None, "TP": None, "FP": "///", "FN": None}
    gname = {"TN": "True negative", "TP": "True positive", "FP": "False positive (wrongly flagged)",
             "FN": "False negative (missed)"}
    bands = ["18-29", "30-39", "40-49", "50+", "Missing / Out-of-range"]
    rows = ["TP", "FN", "FP", "TN"]
    result = {}
    for label, dd in S.items():
        name = selection[label]["chosen"]
        pr = proba(cands[label][name], dd["Xte"])
        pred = (pr >= THRESHOLD).astype(int)
        yt = dd["yte"].to_numpy()
        grp = np.select([(yt == 1) & (pred == 1), (yt == 1) & (pred == 0), (yt == 0) & (pred == 1)],
                        ["TP", "FN", "FP"], default="TN")
        m = ClinicalMask().transform(dd["Xte"]).reset_index(drop=True)
        unk = {k: int(ClinicalMask().transform(dd[k])["Age"].isna().sum()) for k in ("Xfit", "Xcur", "Xte")}
        print(f"{label}: rows with unknown age -> fit side {unk['Xfit']}, curve slice {unk['Xcur']}, test {unk['Xte']}")
        band = pd.cut(m["Age"], [18, 30, 40, 50, 101], right=False, labels=bands[:4]).astype(object)
        band = band.where(m["Age"].notna(), bands[4])
        ct = pd.crosstab(band, grp).reindex(index=bands, columns=groups, fill_value=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.05, 1.25]})
        bottom = np.zeros(len(bands))
        for g in groups:
            vals = ct[g].to_numpy()
            ax1.bar(range(len(bands)), vals, bottom=bottom, width=0.62, color=GREYS(fill[g]), edgecolor=GD,
                    lw=0.7, hatch=hatch[g])
            for i, v in enumerate(vals):
                if v > 0:
                    hat = hatch[g] is not None                 # keep the count legible over the hatching
                    ax1.text(i, bottom[i] + v / 2, str(v), ha="center", va="center", fontsize=8,
                             color=GD if hat else ink_on(fill[g]),
                             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9) if hat else None)
            bottom += vals
        for i, t in enumerate(bottom):
            ax1.text(i, t + 0.8, f"n = {int(t)}" if t > 0 else "none in test rows", ha="center", va="bottom", fontsize=8)
        ax1.set_xticks(range(len(bands)))
        ax1.set_xticklabels([b.replace(" / ", " /\n") for b in bands])
        ax1.set_ylabel("Test rows")
        ax1.set_ylim(0, bottom.max() * 1.15)
        ax1.set_title(f"{label} | {name}: outcomes by age band", loc="left")
        tidy(ax1)

        df_m = m.assign(g=grp)
        med = df_m.groupby("g")[ERR_COLS].median().reindex(rows)
        ins_unknown = df_m.groupby("g")["Insulin"].apply(lambda s: s.isna().mean() * 100).reindex(rows)
        tbl = med.assign(**{"Insulin unknown (%)": ins_unknown})
        nrm = ((tbl - tbl.min()) / (tbl.max() - tbl.min())).fillna(0)
        ax2.imshow(nrm.values, cmap="Greys", vmin=0, vmax=1.25, aspect="auto")
        for i in range(len(rows)):
            for j, col in enumerate(tbl.columns):
                v = tbl.iloc[i, j]
                txt = "-" if pd.isna(v) else (f"{v:.2f}" if col == "PedigreeFunc" else f"{v:.1f}" if col == "BMI" else f"{v:.0f}")
                ax2.text(j, i, txt, ha="center", va="center", fontsize=9, color=ink_on(nrm.iloc[i, j] / 1.25))
        nn = pd.Series(grp).value_counts()
        ax2.set_yticks(range(len(rows)))
        ax2.set_yticklabels([f"{g}  (n = {int(nn.get(g, 0))})" for g in rows])
        ax2.set_xticks(range(len(tbl.columns)))
        ax2.set_xticklabels(tbl.columns, rotation=30, ha="right")
        ax2.set_xticks(np.arange(-0.5, len(tbl.columns), 1), minor=True)
        ax2.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax2.grid(which="minor", color="white", lw=1.5)
        ax2.tick_params(which="both", length=0)
        for sp in ax2.spines.values():
            sp.set_visible(False)
        ax2.set_title("Median of masked values by group (shade: low to high within each column)", loc="left")
        fig.legend([Patch(facecolor=GREYS(fill[g]), edgecolor=GD, hatch=hatch[g]) for g in groups],
                   [gname[g] for g in groups], loc="lower center", ncol=4)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        save(fig, f"error_groups_{fname(label)}.png")

        miss = df_m.groupby("g")[ERR_COLS].apply(lambda g: g.isna().mean()).reindex(rows)
        result[label] = {
            "model": name, "unknown_age_rows": unk,
            "groups": {g: {"n": int(nn.get(g, 0)),
                           "median_masked": {c: med.loc[g, c] for c in ERR_COLS},
                           "share_missing": {c: miss.loc[g, c] for c in ERR_COLS}} for g in rows},
            "by_age_band": {b: {g: int(ct.loc[b, g]) for g in groups} for b in bands},
        }
    return result


# ----------------------------------------------------------------------------------------
# 5. Strict JSON
# ----------------------------------------------------------------------------------------
def to_strict(o, counter):
    """Plain Python types only; NaN and infinity become None (null) and are counted."""
    if isinstance(o, dict):
        return {str(k): to_strict(v, counter) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        o = o.tolist()
    if isinstance(o, (list, tuple)):
        return [to_strict(v, counter) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if not np.isfinite(f):
            counter[0] += 1
            return None
        return f
    if o is None or isinstance(o, str):
        return o
    return str(o)                                        # anything else, kept readable


def _reject(token):
    raise ValueError(f"Non finite number {token} found in JSON")


def write_summary(path, S, cands, searches, selection, test_scores, curves, errors, report, overlap):
    summary = {
        "seed": SEED, "primary_metric": PRIMARY, "threshold": THRESHOLD,
        "weights": "none (no class_weight or scale_pos_weight anywhere)", "threads": 1,
        "xgboost": {"n_jobs": 1, "nthread": 1, "eval_metric": "logloss"},
        "imputer": {"type": "IterativeImputer(BayesianRidge)", "max_iter": 20, "random_state": SEED},
        "scaler": "StandardScaler on the filled numeric columns; missing flags left as 0 or 1",
        "pipeline_steps": ["mask", "flags (made before the imputer)",
                           "prep: impute then scale the eight measurements, flags passed through as 0 or 1",
                           "model"],
        "feature_importance_note": ("Named importances for every fitted model, scaled to add up to 1. "
                                    "Random forest: mean decrease in impurity. XGBoost: gain. Names ending in "
                                    "(missing flag) are the 0 or 1 missing value flags."),
        "curve_fraction_of_training_side": CURVE_FRACTION,
        "splits_note": ("81/19 and 66/34 are separate cuts of the same rows with the same seed and they "
                        "overlap: the 81/19 test rows sit inside the 66/34 test rows, and the extra 66/34 test "
                        "rows are 81/19 training rows. They are not independent experiments."),
        "overlap": overlap,
        "data_cleaning": report,
        "splits": {},
    }
    for label, d in S.items():
        imp = cands[label]["RF default"].named_steps["prep"].named_transformers_["num"].named_steps["impute"]
        models = {}
        imps = importance_table(cands[label])
        for name, p in cands[label].items():
            fam = name.split()[0]
            entry = {"params": p[-1].get_params(),
                     "feature_importance": {k: float(v) for k, v in imps[name].items()},
                     "curve_slice_pr_auc": selection[label]["slice_pr_auc"][name],
                     "test": test_scores[label][name]}
            if name.endswith("grid"):
                gs = searches[label][fam]
                i = gs.best_index_
                entry["search"] = {
                    "grid": {k.replace("model__", ""): v for k, v in GRIDS[fam].items()},
                    "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                    "cv_folds": 5, "n_settings": len(gs.cv_results_["params"]),
                    "best_cv": {m: {"mean": gs.cv_results_[f"mean_test_{m}"][i],
                                    "std": gs.cv_results_[f"std_test_{m}"][i]} for m in SCORING}}
            models[name] = entry
        summary["splits"][label] = {
            "n_fit": len(d["Xfit"]), "n_curve_slice": len(d["Xcur"]), "n_test": len(d["Xte"]),
            "imputer_iterations_used": int(imp.n_iter_),
            "models": models,
            "error_analysis_model": {"name": selection[label]["chosen"], "picked_by": selection[label]["criterion"]},
            "error_analysis": errors[label],
            "learning_curves_pr_auc": {fam: {"x": curves[(label, fam)][0],
                                             "fit_side": curves[(label, fam)][1],
                                             "curve_slice": curves[(label, fam)][2]} for fam in ("RF", "XGB")},
        }
    summary["figures"] = sorted(SAVED_FIGURES)
    counter = [0]
    strict = to_strict(summary, counter)
    strict["nonfinite_values_set_to_null"] = counter[0]
    text = json.dumps(strict, indent=2, allow_nan=False)
    json.loads(text, parse_constant=_reject)               # read it back with a strict parser
    Path(path).write_text(text, encoding="utf-8")
    print(f"Wrote {path.name} (non finite values set to null: {counter[0]})")


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def main():
    setup_style()
    PLOTS.mkdir(exist_ok=True)
    cache_dir = tempfile.mkdtemp(prefix="mlnn_cache_")
    try:
        memory = Memory(location=cache_dir, verbose=0)      # speeds up the grid search, changes no results
        X, y, report = load_data()
        S, overlap = make_splits(X, y)
        cands, searches = fit_candidates(S, memory)
        run_checks(S, cands)

        print("\nPicking the error analysis model on the curve slice (test rows not scored yet)")
        selection = pick_models(S, cands)
        test_scores = score_test(S, cands)
        table = score_table(test_scores)
        table.to_csv(OUT / "test_scores.csv", index=False)
        print("\n" + table.to_string(index=False))

        print("\nDrawing pictures")
        Xm = ClinicalMask().transform(X)                    # separate masked copy; X itself is untouched
        plot_class_counts(y)
        plot_histograms(Xm, y)
        plot_kendall(Xm, y)
        plot_positive_rates(Xm, y)
        plot_confusions(S, test_scores, selection)
        plot_importances(S, cands, selection)
        curves = plot_learning_curves(S, cands)
        errors = plot_error_groups(S, cands, selection)

        write_summary(OUT / "results_summary.json", S, cands, searches, selection, test_scores,
                      curves, errors, report, overlap)
        print(f"Done. {len(SAVED_FIGURES)} pictures are in the folder plots; "
              "results_summary.json and test_scores.csv are next to run_models.py")
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
