"""
Logic behind the "Try any dataset" tab of the Streamlit prototype.

This file follows the same recipe as steps 2 to 4 of the pipeline, applied
to any CSV file that has one yes/no outcome column:

    1. check the file, keep the feature columns the user chose, turn
       numbers stored as text back into numbers, and mark short text
       columns (for example "sex" or "district") as categories
    2. split once into 80 per cent training and 20 per cent test, keeping the
       class mix the same in both halves (stratified split)
    3. tune each chosen model on the training half only, with 5-fold
       cross-validation, scoring on recall of the positive class
    4. score the test half once and report recall, precision, F1, accuracy,
       MCC, ROC-AUC and Brier score
    5. put a 95 per cent bootstrap interval around recall
    6. explain the model: permutation importance for every model, the tree
       rules for the decision tree, the standardised weights for logistic
       regression, and a one-record explanation that shows which values
       pushed a single test record towards or away from the positive class

Preprocessing (filling empty cells, one-hot encoding categories, scaling)
sits inside each model's pipeline, so it is learned from the training folds
only and never sees the test half.

There is no Streamlit code in this file, so every function can be run and
tested on its own. The page layout lives in your_data_tab.py.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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

# A text column with this many different values or fewer is treated as a
# category and one-hot encoded. A text column with more is treated as free
# text or a name, and dropped, because one column per value would swamp the
# model.
MAX_CATEGORIES = 20

# The widest table the models may see after one-hot encoding.
MAX_ENCODED_FEATURES = 200

# Column names that usually hold the outcome. The page offers the first one
# it finds as the default outcome.
OUTCOME_HINT_NAMES = ["diagnosis", "target", "outcome", "class", "label",
                      "y", "status", "result"]

# The text used for an empty cell in a category column. Missingness then
# becomes a category of its own instead of being guessed.
MISSING_CATEGORY = "(missing)"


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


def guess_outcome(df):
    """
    The column the page offers first as the outcome: a two-valued column
    with a usual outcome name (diagnosis, target, class, ...), otherwise the
    first two-valued column, otherwise the last column of the file.
    """
    candidates = find_outcome_candidates(df)
    for name in candidates:
        if str(name).strip().lower() in OUTCOME_HINT_NAMES:
            return name
    if candidates:
        return candidates[0]
    return df.columns[-1]


def outcome_problem(df, column):
    """
    None if the column can be the outcome, otherwise a plain sentence that
    says why not. Only yes/no outcomes are handled.
    """
    n_values = df[column].dropna().astype(str).nunique()
    if n_values == 2:
        return None
    if n_values < 2:
        return ("The column '" + str(column) + "' holds only one value, so "
                "there is nothing to predict. Choose another outcome column.")
    message = ("The column '" + str(column) + "' holds " + str(n_values)
               + " different values. This demo handles yes/no outcomes "
               "only, so the outcome column must hold exactly two values.")
    if pd.api.types.is_numeric_dtype(df[column]) \
            and n_values > MAX_CATEGORIES:
        message += (" If it is a measurement, add a yes/no column to your "
                    "file first, for example 1 when the value is above a "
                    "cut-off you choose and 0 otherwise.")
    else:
        message += (" To use it, add a yes/no column to your file first, "
                    "for example one class against all the others, or merge "
                    "the values into two groups.")
    return message


def is_id_like(name):
    """True for column names that identify a row, such as id or Unnamed: 0."""
    clean = str(name).strip().lower()
    return clean in ID_LIKE_NAMES or clean.startswith("unnamed")


def default_feature_columns(df, outcome_column):
    """Every column except the outcome and identifier columns."""
    return [name for name in df.columns
            if name != outcome_column and not is_id_like(name)]


# ---------------------------------------------------------------------
# Step 2: turn the file into a numeric feature table X and a 0/1 outcome y
# ---------------------------------------------------------------------
def prepare_data(df, outcome_column, positive_value, feature_columns=None):
    """
    Build X and y and say what was kept, dropped or refused.

    positive_value is the outcome the user most wants to catch (for example
    "M" for malignant). It becomes 1 and the other value becomes 0.

    feature_columns is the list of columns the user chose as inputs. If it
    is None, every column except the outcome and identifier columns is used.

    Returns a dictionary with X, y, numeric_columns, categorical_columns,
    notes (plain facts for the user) and errors (reasons the data cannot be
    used). If errors is not empty, X and y are None.
    """
    notes = []
    errors = []

    if outcome_column not in df.columns:
        return _refuse(notes, ["The outcome column '" + str(outcome_column)
                               + "' is not in the file."])
    problem = outcome_problem(df, outcome_column)
    if problem is not None:
        return _refuse(notes, [problem])
    if str(positive_value) not in distinct_values(df, outcome_column):
        return _refuse(notes, ["The value '" + str(positive_value) + "' does "
                               "not appear in the outcome column."])

    if feature_columns is None:
        feature_columns = [name for name in df.columns
                           if name != outcome_column]
    else:
        feature_columns = list(feature_columns)
        missing = [name for name in feature_columns if name not in df.columns]
        if missing:
            return _refuse(notes, ["These chosen columns are not in the "
                                   "file: " + ", ".join(str(c) for c in
                                                        missing) + "."])
        if outcome_column in feature_columns:
            feature_columns.remove(outcome_column)
            notes.append("The outcome column was removed from the inputs. A "
                         "model that is given the answer learns nothing.")
    if len(feature_columns) == 0:
        return _refuse(notes, ["Choose at least one feature column."])

    # Rows without an outcome cannot teach or test anything.
    has_outcome = df[outcome_column].notna()
    dropped_rows = int((~has_outcome).sum())
    if dropped_rows > 0:
        notes.append(str(dropped_rows) + " row(s) with an empty outcome were "
                     "removed.")
    data = df[has_outcome].copy()

    y = (data[outcome_column].astype(str) == str(positive_value)).astype(int)
    features = data[feature_columns].copy()

    # Drop identifier columns by name.
    id_columns = [name for name in features.columns if is_id_like(name)]
    if id_columns:
        features = features.drop(columns=id_columns)
        notes.append("Dropped identifier column(s): " + ", ".join(
            str(c) for c in id_columns) + ". An ID tells the model nothing "
            "real about the outcome.")

    # Sort the columns into numbers and categories.
    #  - true/false columns become 0/1
    #  - a text column whose filled cells are all numbers (for example
    #    "3.5" read as text) becomes numeric again
    #  - a text column with at most MAX_CATEGORIES values is a category; it
    #    is one-hot encoded inside each model's pipeline
    #  - a text column with more values is free text or a name and is dropped
    converted_columns = []
    free_text_columns = []
    for name in features.columns:
        column = features[name]
        if column.dtype == bool:
            features[name] = column.astype(int)
        elif not pd.api.types.is_numeric_dtype(column):
            filled = column.dropna()
            as_number = pd.to_numeric(filled, errors="coerce")
            if len(filled) > 0 and as_number.notna().all():
                features[name] = pd.to_numeric(column, errors="coerce")
                converted_columns.append(name)
            elif filled.astype(str).nunique() > MAX_CATEGORIES:
                free_text_columns.append(name)
            else:
                # Keep empty cells empty; everything else becomes text so
                # that 1 and "1" count as the same category.
                features[name] = column.where(column.isna(),
                                              column.astype(str))
    if converted_columns:
        notes.append("Read as numbers although stored as text: " + ", ".join(
            str(c) for c in converted_columns) + ".")
    if free_text_columns:
        features = features.drop(columns=free_text_columns)
        notes.append("Dropped text column(s) with more than "
                     + str(MAX_CATEGORIES) + " different values: "
                     + ", ".join(str(c) for c in free_text_columns)
                     + ". A column like that is usually free text or a "
                     "name, and one-hot encoding it would swamp the model.")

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

    numeric_columns = [name for name in features.columns
                       if pd.api.types.is_numeric_dtype(features[name])]
    categorical_columns = [name for name in features.columns
                           if name not in numeric_columns]
    if categorical_columns:
        notes.append("Category column(s) that will be one-hot encoded "
                     "(one 0/1 column per value, learned from the training "
                     "half only): " + ", ".join(
                         str(c) for c in categorical_columns) + ".")

    # Infinite values would break scaling. Treat them as missing.
    if numeric_columns:
        features[numeric_columns] = features[numeric_columns].replace(
            [np.inf, -np.inf], np.nan)
    missing_numeric = int(features[numeric_columns].isna().sum().sum())
    missing_category = int(features[categorical_columns].isna().sum().sum())
    if missing_numeric > 0:
        notes.append(str(missing_numeric) + " empty numeric cell(s) will be "
                     "filled with the training-half median of their column. "
                     "The median is learned from the training half only.")
    if missing_category > 0:
        notes.append(str(missing_category) + " empty category cell(s) will "
                     "be treated as a category of their own, '"
                     + MISSING_CATEGORY + "'.")

    # Now the checks that decide whether the data can be used at all.
    n_rows = len(features)
    n_positive = int(y.sum())
    n_negative = n_rows - n_positive
    encoded_width = len(numeric_columns) + sum(
        int(features[name].nunique(dropna=False))
        for name in categorical_columns)

    if features.shape[1] == 0:
        errors.append("No usable feature columns are left. Choose numeric "
                      "columns, or text columns with at most "
                      + str(MAX_CATEGORIES) + " different values.")
    if features.shape[1] > MAX_FEATURES:
        errors.append("This demo accepts at most " + str(MAX_FEATURES)
                      + " feature columns; " + str(features.shape[1])
                      + " were chosen.")
    elif encoded_width > MAX_ENCODED_FEATURES:
        errors.append("After one-hot encoding the categories, the models "
                      "would see " + str(encoded_width) + " columns. This "
                      "demo accepts at most " + str(MAX_ENCODED_FEATURES)
                      + ". Leave out some category columns.")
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
        return _refuse(notes, errors)
    return {"X": features, "y": y, "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "notes": notes, "errors": errors}


def _refuse(notes, errors):
    """The answer prepare_data gives when the data cannot be used."""
    return {"X": None, "y": None, "numeric_columns": [],
            "categorical_columns": [], "notes": notes, "errors": errors}


def split_columns(X):
    """Numeric and category columns of a prepared table, by data type."""
    numeric = [name for name in X.columns
               if pd.api.types.is_numeric_dtype(X[name])]
    return numeric, [name for name in X.columns if name not in numeric]


# ---------------------------------------------------------------------
# Step 3: the models. The grids are the ones used in step 3 of the pipeline.
# Every pipeline starts with a "prepare" step that fills empty cells,
# one-hot encodes the categories and (where the model needs it) scales the
# numbers. Because it sits inside the pipeline, it is fitted on the training
# folds only, inside each cross-validation split.
# ---------------------------------------------------------------------
MODEL_LABELS = {
    "logreg": "L2 Logistic Regression",
    "cart": "Decision Tree (CART)",
    "knn": "K-Nearest Neighbours",
    "gnb": "Gaussian Naive Bayes",
    "svm": "Support Vector Machine (slowest)",
}


def make_prepare_step(numeric_columns, categorical_columns, scale):
    """
    Fill, encode and (optionally) scale. On a file with numeric columns only
    this does exactly what the original imputer and scaler did, so the WDBC
    numbers in Table 4 are unchanged.
    """
    parts = []
    if numeric_columns:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scaler", StandardScaler()))
        parts.append(("num", Pipeline(numeric_steps), list(numeric_columns)))
    if categorical_columns:
        parts.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant",
                                      fill_value=MISSING_CATEGORY)),
            ("onehot", OneHotEncoder(handle_unknown="ignore",
                                     sparse_output=False)),
        ]), list(categorical_columns)))
    return ColumnTransformer(parts, remainder="drop")


def make_model_specs(numeric_columns, categorical_columns):
    specs = {}

    def prepare(scale):
        return make_prepare_step(numeric_columns, categorical_columns, scale)

    specs["logreg"] = (
        Pipeline([
            ("prepare", prepare(scale=True)),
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
            ("prepare", prepare(scale=False)),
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
            ("prepare", prepare(scale=True)),
            ("model", KNeighborsClassifier(p=2)),
        ]),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15],
            "model__weights": ["uniform", "distance"],
        },
    )

    specs["gnb"] = (
        Pipeline([
            ("prepare", prepare(scale=False)),
            ("model", GaussianNB()),
        ]),
        {"model__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    )

    specs["svm"] = (
        Pipeline([
            ("prepare", prepare(scale=True)),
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
def run_models(X, y, model_keys, numeric_columns=None,
               categorical_columns=None):
    """
    Split the data once and tune each chosen model on the training half.

    numeric_columns and categorical_columns come from prepare_data. If they
    are not given, they are read from the column types of X.

    Returns a dictionary holding the split and, for each model, the fitted
    best pipeline, its settings, its cross-validated recall and its
    predicted probabilities on the test half.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED)

    folds = StratifiedKFold(n_splits=5, shuffle=True,
                            random_state=RANDOM_SEED)
    if numeric_columns is None or categorical_columns is None:
        numeric_columns, categorical_columns = split_columns(X)
    specs = make_model_specs(numeric_columns, categorical_columns)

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
            "warning": probability_warning(key, best, X_train, y_train),
        }

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "models": results,
    }


def probability_warning(key, fitted, X_train, y_train):
    """
    The support vector machine gets its probabilities from a second, small
    model (Platt scaling) fitted on internal folds. On a small or nearly
    separable file that second model can come out reversed, so the
    probabilities rank records the opposite way to the SVM's own scores.
    This checks for that on the training half and returns a sentence for
    the page, or None. The numbers are left as they are, so what the page
    shows is what the model really produced.
    """
    if key != "svm" or len(set(y_train)) < 2:
        return None
    by_score = roc_auc_score(y_train, fitted.decision_function(X_train))
    by_probability = roc_auc_score(y_train,
                                   fitted.predict_proba(X_train)[:, 1])
    if (by_score - 0.5) * (by_probability - 0.5) < 0:
        return ("The support vector machine's probabilities run the "
                "opposite way to its own scores on the training half. This "
                "is a known weakness of Platt scaling on small files, so "
                "its probability-based results here are not reliable.")
    return None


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


def model_input_names(fitted):
    """
    The column names the model itself sees, after one-hot encoding. A
    category column "sex" with values F and M becomes "sex = F" and
    "sex = M"; numeric columns keep their names.
    """
    prepare = fitted.named_steps["prepare"]
    names = []
    for part_name, part, columns in prepare.transformers_:
        if part_name == "num":
            names.extend(str(c) for c in columns)
        elif part_name == "cat":
            encoder = part.named_steps["onehot"]
            for column, values in zip(columns, encoder.categories_):
                names.extend(str(column) + " = " + str(v) for v in values)
    return names


def tree_rules(fitted, feature_names=None):
    """
    The decision tree's own if/then rules as text. The names come from the
    fitted pipeline, so one-hot columns read as "sex = F <= 0.50" (not F)
    and "sex = F > 0.50" (F). feature_names is accepted for older callers
    and ignored.
    """
    tree = fitted.named_steps["model"]
    return export_text(tree, feature_names=model_input_names(fitted),
                       max_depth=4)


def logistic_weights(fitted):
    """
    The logistic regression's own weights, the glass-box explanation used
    in step 5. Numbers are standardised, so a weight is the change in
    log-odds for one standard deviation; a one-hot column's weight is the
    change for having that value. The odds ratio is exp(weight).
    """
    model = fitted.named_steps["model"]
    table = pd.DataFrame({"feature": model_input_names(fitted),
                          "weight": model.coef_[0]})
    table["odds_ratio"] = np.exp(table["weight"])
    order = table["weight"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def explain_one_record(fitted, X_train, record, n_background=50):
    """
    Why the model gave one record the probability it did.

    For each column in turn, the record's value is replaced by the values
    that column takes in a fixed sample of training rows (50 by default),
    everything else is left alone, and the predictions are averaged:

        effect = probability(as recorded)
                 - average probability(with that column drawn from training)

    A positive effect means the record's value pushed it towards the
    positive class compared with a typical value from the training half; a
    negative effect means it pulled it away. This is the "remove one
    feature" idea behind SHAP, done one column at a time, so it works for
    every model and needs no extra package. Two columns that carry the same
    information can each look small, so read it alongside the permutation
    table. It describes the model, not the cause of anything.

    record is a one-row DataFrame with the same columns as X_train.
    Returns the probability as recorded and a table sorted by size.
    """
    record = record.iloc[[0]]
    background = X_train.sample(n=min(n_background, len(X_train)),
                                random_state=RANDOM_SEED)
    numeric, _ = split_columns(X_train)
    blocks = []
    for name in X_train.columns:
        block = pd.concat([record] * len(background), ignore_index=True)
        block[numeric] = block[numeric].astype(float)
        block[name] = background[name].to_numpy()
        blocks.append(block)
    swapped = fitted.predict_proba(pd.concat(blocks, ignore_index=True))[:, 1]
    swapped = swapped.reshape(len(X_train.columns), len(background))

    base = float(fitted.predict_proba(record)[:, 1][0])
    table = pd.DataFrame({
        "feature": [str(c) for c in X_train.columns],
        "value": [record.iloc[0][c] for c in X_train.columns],
        "effect": base - swapped.mean(axis=1),
    })
    order = table["effect"].abs().sort_values(ascending=False).index
    return base, table.loc[order].reset_index(drop=True)
