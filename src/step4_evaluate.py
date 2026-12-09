"""
Step 4: Score every model once on the held-out test half.

The test half has not been used for scaling, feature pruning, tuning or
calibration. It is read here for the first time.

What this script does, in order:
  1. Load the test half and every saved model.
  2. Produce predictions and malignant probabilities for each model, and save
     them so the error analysis can be repeated without refitting anything.
  3. Compute the seven headline metrics for each model.
  4. Put a 95 per cent confidence interval around each metric using 2000
     stratified bootstrap resamples of the 114 test rows.
  5. Compare each model with the logistic-regression baseline using
     McNemar's exact test, and correct the six p-values with Holm's method.
  6. Report recall at the screening threshold 0.35 as well as at 0.50, and
     the change in F1 between the 30-feature and the VIF-pruned feature set.
  7. Write Table 4 (primary results) and Table 5 (error and robustness),
     and draw the ROC, calibration and confusion-matrix figures.

The PRIMARY comparison, fixed before any of this was run, is:
    malignant recall, 30-feature set, threshold 0.50.
Everything else in Table 5 is a pre-specified secondary or sensitivity
analysis and is read as supporting evidence, not as a separate headline.

Run it with:  python src/step4_evaluate.py
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROCESSED = os.path.join(ROOT, "data_processed")
MODELS = os.path.join(ROOT, "models_or_framework")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

RANDOM_SEED = 42
BOOTSTRAP_ROUNDS = 2000
SCREENING_THRESHOLD = 0.35
DEFAULT_THRESHOLD = 0.50

for folder in [RESULTS, FIGURES]:
    if not os.path.isdir(folder):
        os.makedirs(folder)

MODEL_LABELS = {
    "dummy_majority": "Baseline 1a: DummyClassifier (majority class)",
    "dummy": "Baseline 1b: DummyClassifier (stratified)",
    "logreg": "Baseline 2: L2 Logistic Regression",
    "cart": "Model 1: Decision Tree (CART)",
    "knn": "Model 2: K-Nearest Neighbours",
    "gnb": "Model 3: Gaussian Naive Bayes",
    "svm": "Model 4: Support Vector Machine",
    "ensemble": "Ensemble: Calibrated Soft-Voting",
}
MODEL_ORDER = ["dummy_majority", "dummy", "logreg", "cart", "knn", "gnb",
               "svm", "ensemble"]

# ---------------------------------------------------------------------
# Step 1: load the test half, the training half and the saved models
# ---------------------------------------------------------------------
test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
y_test = test["diagnosis"].values
X_test_all = test.drop(columns=["diagnosis"])

train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
y_train = train["diagnosis"].values
X_train_all = train.drop(columns=["diagnosis"])

feature_sets = joblib.load(os.path.join(MODELS, "feature_sets.joblib"))

print("Test half:", len(y_test), "rows ->", int((y_test == 0).sum()),
      "benign and", int((y_test == 1).sum()), "malignant")
majority_share = max((y_test == 0).mean(), (y_test == 1).mean())
print("Majority-class accuracy floor on the test half:",
      round(100.0 * majority_share, 2), "per cent")

# A majority-class dummy is added by hand so that the empirical floor appears
# in Table 4. The tuned dummy chose the stratified strategy because
# most_frequent scores zero recall, which the grid search was optimising.
majority_dummy = DummyClassifier(strategy="most_frequent",
                                 random_state=RANDOM_SEED)
majority_dummy.fit(X_train_all, y_train)

loaded = {}
for set_name in ["all30", "vif17"]:
    loaded[set_name] = {}
    for model_name in ["dummy", "logreg", "cart", "knn", "gnb", "svm",
                       "ensemble"]:
        path = os.path.join(MODELS,
                            "model_" + set_name + "_" + model_name + ".joblib")
        loaded[set_name][model_name] = joblib.load(path)
    loaded[set_name]["dummy_majority"] = majority_dummy

# ---------------------------------------------------------------------
# Step 2: predictions and probabilities for every model
# ---------------------------------------------------------------------
predictions = {}
for set_name in ["all30", "vif17"]:
    columns = feature_sets[set_name]
    X = X_test_all[columns]
    predictions[set_name] = {}
    for model_name in MODEL_ORDER:
        model = loaded[set_name][model_name]
        if model_name == "dummy_majority":
            X_for_model = X_test_all        # fitted on all 30 columns
        else:
            X_for_model = X
        probability = model.predict_proba(X_for_model)[:, 1]
        predictions[set_name][model_name] = probability

# Save every probability so the error analysis is reproducible on its own.
saved_predictions = pd.DataFrame({"true_label": y_test})
saved_predictions.insert(0, "test_row", range(len(y_test)))
for set_name in ["all30", "vif17"]:
    for model_name in MODEL_ORDER:
        column = "prob_" + set_name + "_" + model_name
        saved_predictions[column] = predictions[set_name][model_name]
saved_predictions.to_csv(os.path.join(RESULTS, "test_predictions.csv"),
                         index=False)
print("Saved results/test_predictions.csv")


# ---------------------------------------------------------------------
# Step 3: the seven headline metrics
# ---------------------------------------------------------------------
def score_everything(true_labels, probability, threshold=DEFAULT_THRESHOLD):
    """Return the seven headline metrics as a plain dictionary."""
    predicted = (probability >= threshold).astype(int)
    scores = {}
    scores["accuracy"] = accuracy_score(true_labels, predicted)
    scores["recall"] = recall_score(true_labels, predicted, zero_division=0)
    scores["precision"] = precision_score(true_labels, predicted,
                                          zero_division=0)
    scores["f1"] = f1_score(true_labels, predicted, zero_division=0)
    scores["mcc"] = matthews_corrcoef(true_labels, predicted)
    # ROC-AUC needs both classes present; a bootstrap sample always has both
    # because the resampling is stratified.
    if len(np.unique(true_labels)) < 2:
        scores["roc_auc"] = float("nan")
    else:
        scores["roc_auc"] = roc_auc_score(true_labels, probability)
    scores["brier"] = brier_score_loss(true_labels, probability)
    return scores


# ---------------------------------------------------------------------
# Step 4: stratified bootstrap confidence intervals
#
# Benign and malignant rows are resampled separately so that every bootstrap
# sample keeps 72 benign and 42 malignant rows. That holds the class balance
# fixed and keeps ROC-AUC defined in every round.
# ---------------------------------------------------------------------
benign_positions = np.where(y_test == 0)[0]
malignant_positions = np.where(y_test == 1)[0]

random_generator = np.random.default_rng(RANDOM_SEED)
bootstrap_index_sets = []
for _ in range(BOOTSTRAP_ROUNDS):
    drawn_benign = random_generator.choice(benign_positions,
                                           size=len(benign_positions),
                                           replace=True)
    drawn_malignant = random_generator.choice(malignant_positions,
                                              size=len(malignant_positions),
                                              replace=True)
    bootstrap_index_sets.append(np.concatenate([drawn_benign, drawn_malignant]))


def bootstrap_three_intervals(true_labels, probability):
    """
    Walk the resamples once and collect accuracy, recall and ROC-AUC together.

    Accuracy and recall are counted directly with numpy rather than through
    scikit-learn, because the metric functions re-validate their inputs on
    every call and that dominates the run time over 2000 rounds.
    """
    accuracy_values = np.empty(len(bootstrap_index_sets))
    recall_values = np.empty(len(bootstrap_index_sets))
    auc_values = np.empty(len(bootstrap_index_sets))

    predicted = (probability >= DEFAULT_THRESHOLD).astype(int)

    for round_number in range(len(bootstrap_index_sets)):
        index_set = bootstrap_index_sets[round_number]
        sample_true = true_labels[index_set]
        sample_predicted = predicted[index_set]

        accuracy_values[round_number] = np.mean(sample_true == sample_predicted)

        malignant_rows = (sample_true == 1)
        if malignant_rows.sum() == 0:
            recall_values[round_number] = np.nan
        else:
            recall_values[round_number] = np.mean(
                sample_predicted[malignant_rows] == 1)

        auc_values[round_number] = roc_auc_score(sample_true,
                                                 probability[index_set])

    def percentile_pair(values):
        return (float(np.nanpercentile(values, 2.5)),
                float(np.nanpercentile(values, 97.5)))

    return {
        "accuracy": percentile_pair(accuracy_values),
        "recall": percentile_pair(recall_values),
        "roc_auc": percentile_pair(auc_values),
    }


def format_with_interval(point, low, high, places=3):
    """Format a point estimate with its interval, e.g. 0.952 [0.881, 1.000]."""
    return (str(round(point, places)) + " ["
            + str(round(low, places)) + ", "
            + str(round(high, places)) + "]")


settings = pd.read_csv(os.path.join(MODELS, "chosen_settings.csv"))

def cv_recall_for(set_name, model_name):
    """Look up the cross-validated recall recorded in step 3."""
    rows = settings[(settings["feature_set"] == set_name)
                    & (settings["model"] == model_name)]
    if len(rows) == 0:
        return ""
    mean_value = rows.iloc[0]["cv_recall_mean"]
    sd_value = rows.iloc[0]["cv_recall_sd"]
    if pd.isna(mean_value) or mean_value == "":
        return ""
    return str(round(float(mean_value), 3)) + " +/- " + str(round(float(sd_value), 3))


print("Running", BOOTSTRAP_ROUNDS, "bootstrap resamples per model ...")

table4_rows = []
point_scores = {}

for set_name in ["all30", "vif17"]:
    point_scores[set_name] = {}
    for model_name in MODEL_ORDER:
        probability = predictions[set_name][model_name]
        scores = score_everything(y_test, probability)
        point_scores[set_name][model_name] = scores

        if set_name == "all30":
            intervals = bootstrap_three_intervals(y_test, probability)
            accuracy_interval = intervals["accuracy"]
            recall_interval = intervals["recall"]
            auc_interval = intervals["roc_auc"]
            print("   bootstrapped", MODEL_LABELS[model_name])

            table4_rows.append({
                "Model": MODEL_LABELS[model_name],
                "CV recall (mean +/- SD)": cv_recall_for(set_name, model_name),
                "Test accuracy (95% CI)": format_with_interval(
                    scores["accuracy"], accuracy_interval[0], accuracy_interval[1]),
                "Test malignant recall (95% CI)": format_with_interval(
                    scores["recall"], recall_interval[0], recall_interval[1]),
                "Test precision": round(scores["precision"], 3),
                "Test F1": round(scores["f1"], 3),
                "Test MCC": round(scores["mcc"], 3),
                "Test ROC-AUC (95% CI)": format_with_interval(
                    scores["roc_auc"], auc_interval[0], auc_interval[1]),
                "Test Brier": round(scores["brier"], 4),
            })

table4 = pd.DataFrame(table4_rows)
table4.to_csv(os.path.join(RESULTS, "table4_primary_results.csv"), index=False)
print("Saved results/table4_primary_results.csv")

# ---------------------------------------------------------------------
# Step 5: McNemar's exact test against the logistic-regression baseline,
# with Holm's correction over the six comparisons
# ---------------------------------------------------------------------
baseline_predicted = (predictions["all30"]["logreg"] >= DEFAULT_THRESHOLD).astype(int)
baseline_correct = (baseline_predicted == y_test)

comparison_models = ["dummy", "cart", "knn", "gnb", "svm", "ensemble"]
mcnemar_rows = []

for model_name in comparison_models:
    model_predicted = (predictions["all30"][model_name] >= DEFAULT_THRESHOLD).astype(int)
    model_correct = (model_predicted == y_test)

    # The 2x2 table counts rows where the two models disagree.
    both_right = int(np.sum(baseline_correct & model_correct))
    baseline_only = int(np.sum(baseline_correct & ~model_correct))
    model_only = int(np.sum(~baseline_correct & model_correct))
    both_wrong = int(np.sum(~baseline_correct & ~model_correct))

    table = [[both_right, baseline_only], [model_only, both_wrong]]
    result = mcnemar(table, exact=True)

    mcnemar_rows.append({
        "model": MODEL_LABELS[model_name],
        "only_baseline_correct": baseline_only,
        "only_this_model_correct": model_only,
        "raw_p_value": float(result.pvalue),
        "delta_f1_vs_baseline": round(
            point_scores["all30"][model_name]["f1"]
            - point_scores["all30"]["logreg"]["f1"], 4),
        "delta_brier_vs_baseline": round(
            point_scores["all30"][model_name]["brier"]
            - point_scores["all30"]["logreg"]["brier"], 4),
    })

# Holm's correction: sort the raw p-values from smallest to largest, then
# multiply the k-th smallest by (number of tests - k + 1), and make the
# sequence non-decreasing.
mcnemar_table = pd.DataFrame(mcnemar_rows).sort_values("raw_p_value").reset_index(drop=True)
number_of_tests = len(mcnemar_table)
holm_values = []
running_maximum = 0.0
for position in range(number_of_tests):
    raw_p = mcnemar_table.loc[position, "raw_p_value"]
    adjusted = raw_p * (number_of_tests - position)
    if adjusted > 1.0:
        adjusted = 1.0
    if adjusted < running_maximum:
        adjusted = running_maximum
    running_maximum = adjusted
    holm_values.append(adjusted)

mcnemar_table["holm_adjusted_p"] = [round(v, 4) for v in holm_values]
mcnemar_table["significant_at_0.05_after_holm"] = mcnemar_table["holm_adjusted_p"] < 0.05
mcnemar_table["raw_p_value"] = mcnemar_table["raw_p_value"].round(4)
mcnemar_table.to_csv(os.path.join(RESULTS, "mcnemar_tests.csv"), index=False)
print("Saved results/mcnemar_tests.csv")

# ---------------------------------------------------------------------
# Step 6: Table 5, the error and robustness table
# ---------------------------------------------------------------------
table5_rows = []
for model_name in MODEL_ORDER:
    probability = predictions["all30"][model_name]
    predicted_default = (probability >= DEFAULT_THRESHOLD).astype(int)
    matrix = confusion_matrix(y_test, predicted_default, labels=[0, 1])
    true_negative = int(matrix[0][0])
    false_positive = int(matrix[0][1])
    false_negative = int(matrix[1][0])
    true_positive = int(matrix[1][1])

    recall_at_screening = recall_score(
        y_test, (probability >= SCREENING_THRESHOLD).astype(int),
        zero_division=0)

    delta_f1_regimes = (point_scores["vif17"][model_name]["f1"]
                        - point_scores["all30"][model_name]["f1"])

    if model_name == "logreg":
        mcnemar_cell = "reference baseline"
    elif model_name == "dummy_majority":
        mcnemar_cell = "not tested (floor only)"
    else:
        row = mcnemar_table[mcnemar_table["model"] == MODEL_LABELS[model_name]]
        mcnemar_cell = ("raw p=" + str(row.iloc[0]["raw_p_value"])
                        + "; Holm p=" + str(row.iloc[0]["holm_adjusted_p"])
                        + "; dF1=" + str(row.iloc[0]["delta_f1_vs_baseline"]))

    table5_rows.append({
        "Model": MODEL_LABELS[model_name],
        "Confusion matrix TP/FN/FP/TN": (str(true_positive) + "/"
                                         + str(false_negative) + "/"
                                         + str(false_positive) + "/"
                                         + str(true_negative)),
        "Missed malignancies (FN)": false_negative,
        "Recall at 0.35 vs 0.50": (str(round(recall_at_screening, 3)) + " vs "
                                   + str(round(point_scores["all30"][model_name]["recall"], 3))),
        "McNemar vs LR baseline (Holm corrected)": mcnemar_cell,
        "F1 change, VIF17 minus all30": round(delta_f1_regimes, 4),
    })

table5 = pd.DataFrame(table5_rows)
table5.to_csv(os.path.join(RESULTS, "table5_error_robustness.csv"), index=False)
print("Saved results/table5_error_robustness.csv")

# A compact note recording which comparison is the headline one.
note_lines = [
    "PRIMARY AND SECONDARY ANALYSES",
    "",
    "Primary comparison (fixed before the test half was opened):",
    "  malignant recall, 30-feature set, threshold 0.50,",
    "  each model against the L2 logistic-regression baseline.",
    "",
    "Secondary and sensitivity analyses, all pre-specified:",
    "  - accuracy, precision, F1, MCC, ROC-AUC and Brier score on the same split",
    "  - recall at the screening threshold 0.35",
    "  - the VIF-pruned 17-feature arm",
    "  - McNemar's exact test over six model-versus-baseline comparisons,",
    "    with Holm's correction applied across those six p-values",
    "",
    "The test half (n = 114) was read once, after every setting in step 3 was",
    "frozen. The secondary analyses reuse those same saved predictions and are",
    "reported as supporting evidence, not as separate headline findings.",
    "",
    "Test-half composition: " + str(int((y_test == 0).sum())) + " benign and "
    + str(int((y_test == 1).sum())) + " malignant.",
    "One malignant case is worth "
    + str(round(100.0 / int((y_test == 1).sum()), 2))
    + " percentage points of recall.",
    "Majority-class accuracy floor: " + str(round(100.0 * majority_share, 2)) + " per cent.",
]
note_file = open(os.path.join(RESULTS, "analysis_plan_note.txt"), "w")
note_file.write("\n".join(note_lines) + "\n")
note_file.close()
print("Saved results/analysis_plan_note.txt")

# ---------------------------------------------------------------------
# Step 7: figures
# ---------------------------------------------------------------------
plot_models = ["logreg", "cart", "knn", "gnb", "svm", "ensemble"]

# ROC curves
figure, axis = plt.subplots(figsize=(7, 6))
for model_name in plot_models:
    probability = predictions["all30"][model_name]
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
    area = point_scores["all30"][model_name]["roc_auc"]
    axis.plot(false_positive_rate, true_positive_rate,
              label=model_name + " (AUC " + str(round(area, 3)) + ")")
axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="chance")
axis.set_xlabel("False positive rate")
axis.set_ylabel("True positive rate (malignant recall)")
axis.set_title("ROC curves on the held-out test half (n = 114)")
axis.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_roc_curves.png"), dpi=300)
plt.close()

# Calibration curves
figure, axis = plt.subplots(figsize=(7, 6))
for model_name in plot_models:
    probability = predictions["all30"][model_name]
    observed, predicted_mean = calibration_curve(y_test, probability,
                                                 n_bins=8, strategy="quantile")
    brier = point_scores["all30"][model_name]["brier"]
    axis.plot(predicted_mean, observed, marker="o",
              label=model_name + " (Brier " + str(round(brier, 4)) + ")")
axis.plot([0, 1], [0, 1], linestyle="--", color="grey",
          label="perfect calibration")
axis.set_xlabel("Mean predicted probability of malignancy")
axis.set_ylabel("Observed share malignant")
axis.set_title("Calibration on the held-out test half (8 quantile bins)")
axis.legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_calibration_curves.png"), dpi=300)
plt.close()

# Confusion matrix of the model with the highest test recall
best_name = None
best_recall = -1.0
for model_name in plot_models:
    this_recall = point_scores["all30"][model_name]["recall"]
    if this_recall > best_recall:
        best_recall = this_recall
        best_name = model_name

best_predicted = (predictions["all30"][best_name] >= DEFAULT_THRESHOLD).astype(int)
matrix = confusion_matrix(y_test, best_predicted, labels=[0, 1])
figure, axis = plt.subplots(figsize=(5.5, 4.5))
axis.imshow(matrix, cmap="Blues")
for row_index in range(2):
    for column_index in range(2):
        axis.text(column_index, row_index, str(matrix[row_index][column_index]),
                  ha="center", va="center", fontsize=16)
axis.set_xticks([0, 1])
axis.set_xticklabels(["Predicted benign", "Predicted malignant"])
axis.set_yticks([0, 1])
axis.set_yticklabels(["Actually benign", "Actually malignant"])
axis.set_title("Confusion matrix, " + best_name + " (test half)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_confusion_matrix.png"), dpi=300)
plt.close()

print("Saved three figures to figures/")
print("")
print("Highest test recall:", best_name, "at", round(best_recall, 4))
print("Step 4 finished.")
