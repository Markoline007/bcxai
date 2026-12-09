"""
Logic behind the "Try your own data" tab of the Streamlit prototype.

This file follows the same recipe as steps 2 to 4 of the pipeline, applied
to any CSV file that has one yes/no outcome column:

    1. check the file and keep only usable numeric columns
    2. split once into 80 per cent training and 20 per cent test, keeping the
       class mix the same in both halves (stratified split)
    3. tune each chosen model on the training half only, with 5-fold
       cross-validation, scoring on recall of the positive class
    4. score the test half once and report recall, precision, F1, accuracy,
       MCC, ROC-AUC and Brier score
    5. put a 95 per cent bootstrap interval around recall
    6. explain the model with permutation importance (and the tree rules if
       the model is a decision tree)

There is no Streamlit code in this file, so every function can be run and
tested on its own. The page layout lives in your_data_tab.py.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

RANDOM_SEED = 42

# Limits for the free hosted demo. A larger file is refused with a message
# instead of being cut down silently.
MAX_ROWS = 5000
MAX_FEATURES = 100
MAX_ROWS_SVM = 1500
MIN_ROWS = 40
MIN_PER_CLASS = 10

# Column names that identify a row but say nothing about the outcome. Keeping
# one of these would let a model memorise rows instead of learning anything.
ID_LIKE_NAMES = ["id", "index", "patient_id", "patientid", "record_id"]


# ---------------------------------------------------------------------
# Step 1: look at the file and find the columns that could be the outcome
# ---------------------------------------------------------------------
def find_outcome_candidates(df):
    """Return the columns that hold exactly two distinct values."""
    candidates = []
    for name in df.columns:
        distinct = df[name].dropna().astype(str).unique()
        if len(distinct) == 2:
            candidates.append(name)
    return candidates


def rarer_value(df, column):
    """The less common of the two outcome values. It is usually the one you
    want to catch, so the page offers it first."""
    counts = df[column].dropna().astype(str).value_counts()
    return str(counts.index[-1])


def distinct_values(df, column):
    """The two values of an outcome column, as text, sorted."""
    values = df[column].dropna().astype(str).unique()
    return sorted(values)


# ---------------------------------------------------------------------
# Step 2: turn the file into a numeric feature table X and a 0/1 outcome y
# ---------------------------------------------------------------------
def prepare_data(df, outcome_column, positive_value):
    """
    Build X and y and say what was kept, dropped or refused.

    positive_value is the outcome the user most wants to catch (for example
    "M" for malignant). It becomes 1 and the other value becomes 0.

    Returns a dictionary with X, y, notes (plain facts for the user) and
    errors (reasons the data cannot be used). If errors is not empty, X and y
    are None.
    """
    notes = []
    errors = []

    # Rows without an outcome cannot teach or test anything.
    has_outcome = df[outcome_column].notna()
    dropped_rows = int((~has_outcome).sum())
    if dropped_rows > 0:
        notes.append(str(dropped_rows) + " row(s) with an empty outcome were "
                     "removed.")
    data = df[has_outcome].copy()

    y = (data[outcome_column].astype(str) == str(positive_value)).astype(int)
    features = data.drop(columns=[outcome_column])

    # Drop identifier columns by name.
    id_columns = []
    for name in features.columns:
        if str(name).strip().lower() in ID_LIKE_NAMES \
                or str(name).strip().lower().startswith("unnamed"):
            id_columns.append(name)
    if id_columns:
        features = features.drop(columns=id_columns)
        notes.append("Dropped identifier column(s): " + ", ".join(
            str(c) for c in id_columns) + ". An ID tells the model nothing "
            "real about the outcome.")

    # Keep numeric and true/false columns. Text columns are dropped, not
    # guessed at, because turning text into numbers is a modelling decision
    # this tab does not make for you.
    text_columns = []
    for name in features.columns:
        if features[name].dtype == bool:
            features[name] = features[name].astype(int)
        elif not pd.api.types.is_numeric_dtype(features[name]):
            text_columns.append(name)
    if text_columns:
        features = features.drop(columns=text_columns)
        notes.append("Dropped non-numeric column(s): " + ", ".join(
            str(c) for c in text_columns) + ". Only numeric columns are "
            "used in this demo.")

    # Drop columns that are mostly empty or never change.
    sparse_columns = []
    constant_columns = []
    for name in features.columns:
        if features[name].isna().mean() > 0.5:
            sparse_columns.append(name)
        elif features[name].nunique(dropna=True) <= 1:
            constant_columns.append(name)
    if sparse_columns:
        features = features.drop(columns=sparse_columns)
        notes.append("Dropped column(s) that are more than half empty: "
                     + ", ".join(str(c) for c in sparse_columns) + ".")
    if constant_columns:
        features = features.drop(columns=constant_columns)
        notes.append("Dropped column(s) with a single value: "
                     + ", ".join(str(c) for c in constant_columns) + ".")

    # Infinite values would break scaling. Treat them as missing.
    features = features.replace([np.inf, -np.inf], np.nan)
    missing_cells = int(features.isna().sum().sum())
    if missing_cells > 0:
        notes.append(str(missing_cells) + " empty cell(s) will be filled "
                     "with the training-half median of their column. The "
                     "median is learned from the training half only.")

    # Now the checks that decide whether the data can be used at all.
    n_rows = len(features)
    n_positive = int(y.sum())
    n_negative = n_rows - n_positive

    if features.shape[1] == 0:
        errors.append("No usable numeric feature columns are left.")
    if features.shape[1] > MAX_FEATURES:
        errors.append("This demo accepts at most " + str(MAX_FEATURES)
                      + " feature columns; the file has "
                      + str(features.shape[1]) + ".")
    if n_rows > MAX_ROWS:
        errors.append("This demo accepts at most " + str(MAX_ROWS)
                      + " rows; the file has " + str(n_rows) + ".")
    if n_rows < MIN_ROWS:
        errors.append("At least " + str(MIN_ROWS) + " rows are needed; the "
                      "file has " + str(n_rows) + ".")
    if n_positive < MIN_PER_CLASS or n_negative < MIN_PER_CLASS:
        errors.append("Each outcome class needs at least "
                      + str(MIN_PER_CLASS) + " rows. This file has "
                      + str(n_positive) + " positive and "
                      + str(n_negative) + " negative.")

    duplicates = int(features.duplicated().sum())
    if duplicates > 0:
        notes.append(str(duplicates) + " duplicated feature row(s) found. "
                     "Duplicates can sit in both halves of a split and make "
                     "the test score look better than it is.")

    if errors:
        return {"X": None, "y": None, "notes": notes, "errors": errors}
    return {"X": features, "y": y, "notes": notes, "errors": errors}


# ---------------------------------------------------------------------
# Step 3: the models. The grids are the ones used in step 3 of the pipeline.
# Every pipeline starts with an imputer so that empty cells are filled from
# the training half only, inside each cross-validation fold.
# ---------------------------------------------------------------------
MODEL_LABELS = {
    "logreg": "L2 Logistic Regression",
    "cart": "Decision Tree (CART)",
    "knn": "K-Nearest Neighbours",
    "gnb": "Gaussian Naive Bayes",
    "svm": "Support Vector Machine (slowest)",
}


def make_model_specs():
    specs = {}

    specs["logreg"] = (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(penalty="l2", max_iter=5000,
                                         random_state=RANDOM_SEED)),
        ]),
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        },
    )

    specs["cart"] = (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(random_state=RANDOM_SEED)),
        ]),
        {
            "model__criterion": ["gini", "entropy"],
            "model__max_depth": [3, 4, 5, 6],
            "model__min_samples_leaf": [2, 5, 10],
        },
    )

    specs["knn"] = (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(p=2)),
        ]),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15],
            "model__weights": ["uniform", "distance"],
        },
    )

    specs["gnb"] = (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GaussianNB()),
        ]),
        {"model__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    )

    specs["svm"] = (
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(probability=True, random_state=RANDOM_SEED)),
        ]),
        [
            {
                "model__kernel": ["linear"],
                "model__C": [0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
            {
                "model__kernel": ["rbf"],
                "model__C": [0.1, 1, 10],
                "model__gamma": ["scale", 0.01, 0.1],
                "model__class_weight": [None, "balanced"],
            },
        ],
    )
    return specs


# ---------------------------------------------------------------------
# Step 4: split once, tune on the training half, keep the test half aside
# ---------------------------------------------------------------------
def run_models(X, y, model_keys):
    """
    Split the data once and tune each chosen model on the training half.

    Returns a dictionary holding the split and, for each model, the fitted
    best pipeline, its settings, its cross-validated recall and its
    predicted probabilities on the test half.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED)

    folds = StratifiedKFold(n_splits=5, shuffle=True,
                            random_state=RANDOM_SEED)
    specs = make_model_specs()

    results = {}
    for key in model_keys:
        pipeline, grid = specs[key]
        search = GridSearchCV(pipeline, grid, scoring="recall", cv=folds,
                              n_jobs=1, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        results[key] = {
            "fitted": best,
            "settings": search.best_params_,
            "cv_recall": float(search.best_score_),
            "test_probability": best.predict_proba(X_test)[:, 1],
        }

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "models": results,
    }


# ---------------------------------------------------------------------
# Step 5: scores on the test half
# ---------------------------------------------------------------------
def score_at_threshold(y_true, probability, threshold):
    """Confusion counts and the headline scores at one decision threshold."""
    y_true = np.asarray(y_true)
    predicted = (np.asarray(probability) >= threshold).astype(int)

    true_pos = int(((predicted == 1) & (y_true == 1)).sum())
    false_pos = int(((predicted == 1) & (y_true == 0)).sum())
    false_neg = int(((predicted == 0) & (y_true == 1)).sum())
    true_neg = int(((predicted == 0) & (y_true == 0)).sum())

    # Guard every division. A model that never predicts positive has no
    # precision, and we report 0 instead of crashing.
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else 0.0
    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    accuracy = (true_pos + true_neg) / len(y_true)
    if len(set(predicted)) > 1:
        mcc = float(matthews_corrcoef(y_true, predicted))
    else:
        mcc = 0.0

    return {"tp": true_pos, "fp": false_pos, "fn": false_neg, "tn": true_neg,
            "recall": recall, "precision": precision, "f1": f1,
            "accuracy": accuracy, "mcc": mcc}


def threshold_free_scores(y_true, probability):
    """ROC-AUC and Brier score. Neither depends on the threshold."""
    return {"roc_auc": float(roc_auc_score(y_true, probability)),
            "brier": float(brier_score_loss(y_true, probability))}


def bootstrap_recall_interval(y_true, probability, threshold,
                              n_resamples=2000):
    """
    95 per cent percentile bootstrap interval for recall.

    Recall only depends on the positive records, so each resample draws the
    positive records again with replacement and recomputes the share the
    model caught. 2000 resamples, as in step 4.
    """
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    positive_probability = probability[y_true == 1]
    caught = (positive_probability >= threshold).astype(float)

    rng = np.random.default_rng(RANDOM_SEED)
    draws = rng.integers(0, len(caught), size=(n_resamples, len(caught)))
    recalls = caught[draws].mean(axis=1)
    low, high = np.percentile(recalls, [2.5, 97.5])
    return float(low), float(high)


def majority_class_accuracy(y_test):
    """Accuracy of always predicting the larger class: the floor to beat."""
    y_test = np.asarray(y_test)
    share_positive = y_test.mean()
    return float(max(share_positive, 1 - share_positive))


# ---------------------------------------------------------------------
# Step 6: explanations
# ---------------------------------------------------------------------
def permutation_table(fitted, X_test, y_test):
    """
    How much the test ROC-AUC drops when one column is shuffled.

    A big drop means the model leaned on that column. Ten shuffles per
    column keep the page fast; step 5 uses 30 on recall.
    """
    result = permutation_importance(
        fitted, X_test, y_test, scoring="roc_auc", n_repeats=10,
        random_state=RANDOM_SEED, n_jobs=1)
    table = pd.DataFrame({
        "feature": list(X_test.columns),
        "auc_drop": result.importances_mean,
        "spread": result.importances_std,
    })
    return table.sort_values("auc_drop", ascending=False).reset_index(
        drop=True)


def tree_rules(fitted, feature_names):
    """The decision tree's own if/then rules as text."""
    tree = fitted.named_steps["model"]
    return export_text(tree, feature_names=list(feature_names), max_depth=4)
