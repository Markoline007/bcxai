"""
Step 3: Tune every model on the training half only, then save them.

Nothing in this script ever touches the test half. All choices are made with
5-fold stratified cross-validation inside the 455 training rows.

What this script does, in order:
  1. Load the training half and the VIF-pruned feature list.
  2. Define the seven estimators and the search grid for each one.
  3. For each of the two feature sets (all 30 features, and the 17 that
     survive VIF pruning), run a grid search for every estimator and keep
     the configuration with the best cross-validated malignant recall.
  4. Build the calibrated soft-voting ensemble: calibrate logistic
     regression, the decision tree and the SVM one at a time, choose
     sigmoid or isotonic for each by cross-validated Brier score, then
     compare equal weights against recall weights.
  5. Save every fitted model and a table of the chosen settings.

Run it with:  python src/step3_train_models.py
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROCESSED = os.path.join(ROOT, "data_processed")
MODELS = os.path.join(ROOT, "models_or_framework")

RANDOM_SEED = 42
if not os.path.isdir(MODELS):
    os.makedirs(MODELS)

# The same fold layout is reused everywhere so that every model is judged
# on identical splits.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

# ---------------------------------------------------------------------
# Step 1: load the training half and the two feature lists
# ---------------------------------------------------------------------
train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
y_train = train["diagnosis"].values
X_train_all = train.drop(columns=["diagnosis"])

kept_file = open(os.path.join(PROCESSED, "vif_kept_features.txt"))
vif_features = kept_file.read().split()
kept_file.close()

feature_sets = {
    "all30": list(X_train_all.columns),
    "vif17": vif_features,
}
print("Feature sets:", {k: len(v) for k, v in feature_sets.items()})


# ---------------------------------------------------------------------
# Step 2: one function per estimator, returning the model and its grid
#
# Scale-sensitive models are wrapped in a Pipeline so that StandardScaler is
# fitted on the four training folds of each split and never on the fold being
# scored. That is what keeps the cross-validation free of leakage.
# ---------------------------------------------------------------------
def make_search_specs():
    specs = {}

    specs["dummy"] = (
        DummyClassifier(random_state=RANDOM_SEED),
        {"strategy": ["most_frequent", "stratified"]},
    )

    specs["logreg"] = (
        Pipeline([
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
        DecisionTreeClassifier(random_state=RANDOM_SEED),
        {
            "criterion": ["gini", "entropy"],
            "max_depth": [3, 4, 5, 6],
            "min_samples_leaf": [2, 5, 10],
        },
    )

    specs["knn"] = (
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(p=2)),
        ]),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15],
            "model__weights": ["uniform", "distance"],
        },
    )

    specs["gnb"] = (
        GaussianNB(),
        {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    )

    # The SVM grid is written as two separate dictionaries. The linear kernel
    # ignores gamma, so putting gamma in a single combined grid would fit the
    # same linear model three times for nothing.
    specs["svm"] = (
        Pipeline([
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
# Step 3: run the grid searches
# ---------------------------------------------------------------------
settings_rows = []

for set_name in ["all30", "vif17"]:
    columns = feature_sets[set_name]
    X = X_train_all[columns]
    print("")
    print("=== Feature set:", set_name, "with", len(columns), "features ===")

    specs = make_search_specs()
    tuned_models = {}

    for model_name in ["dummy", "logreg", "cart", "knn", "gnb", "svm"]:
        estimator, grid = specs[model_name]
        search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            scoring="recall",         # recall on the malignant class
            cv=folds,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X, y_train)

        tuned_models[model_name] = search.best_estimator_
        best_index = search.best_index_
        mean_recall = search.cv_results_["mean_test_recall"] if \
            "mean_test_recall" in search.cv_results_ else \
            search.cv_results_["mean_test_score"]
        sd_recall = search.cv_results_["std_test_score"][best_index]

        print(model_name, "-> CV recall",
              round(float(search.best_score_), 4),
              "+/-", round(float(sd_recall), 4))
        print("   best settings:", search.best_params_)

        settings_rows.append({
            "feature_set": set_name,
            "model": model_name,
            "cv_recall_mean": round(float(search.best_score_), 4),
            "cv_recall_sd": round(float(sd_recall), 4),
            "best_parameters": str(search.best_params_),
        })

    # -----------------------------------------------------------------
    # Step 4: the calibrated soft-voting ensemble
    #
    # Raw tree leaf proportions and SVM margin scores make poor
    # probabilities, so each base model is calibrated first. For each one we
    # try Platt scaling (sigmoid) and isotonic regression, and keep whichever
    # gives the lower cross-validated Brier score.
    # -----------------------------------------------------------------
    print("Building the calibrated soft-voting ensemble ...")
    calibrated_bases = []

    for base_name in ["logreg", "cart", "svm"]:
        base_model = tuned_models[base_name]
        brier_by_method = {}

        for method in ["sigmoid", "isotonic"]:
            wrapped = CalibratedClassifierCV(
                estimator=base_model, method=method, cv=folds)
            # cross_val_predict gives an out-of-fold probability for every
            # training row, so the Brier score below is not fitted on itself.
            out_of_fold_probability = cross_val_predict(
                wrapped, X, y_train, cv=folds, method="predict_proba")[:, 1]
            brier = float(np.mean((out_of_fold_probability - y_train) ** 2))
            brier_by_method[method] = brier

        if brier_by_method["sigmoid"] <= brier_by_method["isotonic"]:
            chosen_method = "sigmoid"
        else:
            chosen_method = "isotonic"

        print("  ", base_name, "calibration Brier scores:",
              {k: round(v, 4) for k, v in brier_by_method.items()},
              "-> chose", chosen_method)

        calibrated = CalibratedClassifierCV(
            estimator=base_model, method=chosen_method, cv=folds)
        calibrated_bases.append((base_name, calibrated))

        settings_rows.append({
            "feature_set": set_name,
            "model": "calibration_" + base_name,
            "cv_recall_mean": "",
            "cv_recall_sd": "",
            "best_parameters": ("method=" + chosen_method
                                + "; sigmoid_brier="
                                + str(round(brier_by_method["sigmoid"], 4))
                                + "; isotonic_brier="
                                + str(round(brier_by_method["isotonic"], 4))),
        })

    # Compare equal weights against weights taken from each base model's
    # cross-validated recall.
    recall_weights = []
    for base_name, _ in calibrated_bases:
        for row in settings_rows:
            if row["feature_set"] == set_name and row["model"] == base_name:
                recall_weights.append(float(row["cv_recall_mean"]))
                break

    weight_options = {
        "equal": None,
        "cv_recall": recall_weights,
    }
    ensemble_scores = {}
    for option_name in ["equal", "cv_recall"]:
        candidate = VotingClassifier(
            estimators=calibrated_bases,
            voting="soft",
            weights=weight_options[option_name],
        )
        scores = cross_val_score(candidate, X, y_train,
                                 scoring="recall", cv=folds, n_jobs=-1)
        ensemble_scores[option_name] = (float(np.mean(scores)),
                                        float(np.std(scores)))
        print("   soft voting with", option_name, "weights -> CV recall",
              round(float(np.mean(scores)), 4))

    if ensemble_scores["equal"][0] >= ensemble_scores["cv_recall"][0]:
        chosen_weights_name = "equal"
    else:
        chosen_weights_name = "cv_recall"

    ensemble = VotingClassifier(
        estimators=calibrated_bases,
        voting="soft",
        weights=weight_options[chosen_weights_name],
    )
    ensemble.fit(X, y_train)
    tuned_models["ensemble"] = ensemble

    print("   chose", chosen_weights_name, "weights for the ensemble")
    settings_rows.append({
        "feature_set": set_name,
        "model": "ensemble",
        "cv_recall_mean": round(ensemble_scores[chosen_weights_name][0], 4),
        "cv_recall_sd": round(ensemble_scores[chosen_weights_name][1], 4),
        "best_parameters": ("soft voting over calibrated logreg + cart + svm; "
                            "weights=" + chosen_weights_name),
    })

    # -----------------------------------------------------------------
    # Step 5: save every fitted model for this feature set
    # -----------------------------------------------------------------
    for model_name in tuned_models:
        file_name = "model_" + set_name + "_" + model_name + ".joblib"
        joblib.dump(tuned_models[model_name], os.path.join(MODELS, file_name))
    print("   saved", len(tuned_models), "models for", set_name)

# Save the feature lists next to the models so that step 4 and the Streamlit
# app always use exactly the columns a model was trained on.
joblib.dump(feature_sets, os.path.join(MODELS, "feature_sets.joblib"))

settings = pd.DataFrame(settings_rows)
settings.to_csv(os.path.join(MODELS, "chosen_settings.csv"), index=False)
print("")
print("Saved models_or_framework/chosen_settings.csv")
print("Step 3 finished.")
