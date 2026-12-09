"""
Step 5: Explain the models two ways and check whether the two agree.

Path A, glass box: read the logic straight out of the models that have
readable logic. That means the root-to-leaf rules of the decision tree and
the standardised odds ratios of the logistic regression.

Path B, post hoc: ask an outside method what each model relied on. That
means permutation importance measured on the test half, and SHAP values.

The two paths are then compared. If they disagree, the reason matters: the
size features in this dataset are geometrically locked together, so a method
that splits credit between them can look very different from one that does
not.

What this script does, in order:
  1. Print and save the decision-tree rules, and draw the tree.
  2. Save the logistic-regression coefficients as odds ratios.
  3. Measure permutation importance on the test half using malignant recall.
  4. Compute SHAP values: exact for the linear and tree models, approximate
     (KernelSHAP with a small background summary) for the rest.
  5. Rank the features under every model and measure how far the rankings
     agree, using Spearman rank correlation.
  6. Draw a SHAP summary plot and waterfall plots for the errors.

Run it with:  python src/step5_explain.py
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.tree import export_text, plot_tree

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROCESSED = os.path.join(ROOT, "data_processed")
MODELS = os.path.join(ROOT, "models_or_framework")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

RANDOM_SEED = 42
PERMUTATION_REPEATS = 30
BACKGROUND_CLUSTERS = 10      # kmeans summary size for KernelSHAP
KERNEL_SAMPLES = 100          # coalitions sampled per explained row

# ---------------------------------------------------------------------
# Load the data and the models trained on all 30 features
# ---------------------------------------------------------------------
train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))

y_train = train["diagnosis"].values
y_test = test["diagnosis"].values
X_train = train.drop(columns=["diagnosis"])
X_test = test.drop(columns=["diagnosis"])
feature_names = list(X_train.columns)

models = {}
for model_name in ["logreg", "cart", "knn", "gnb", "svm", "ensemble"]:
    path = os.path.join(MODELS, "model_all30_" + model_name + ".joblib")
    models[model_name] = joblib.load(path)

print("Loaded 6 models trained on all 30 features")

# ---------------------------------------------------------------------
# Step 1: the decision tree in plain rules
# ---------------------------------------------------------------------
tree_model = models["cart"]
rules_text = export_text(tree_model, feature_names=feature_names,
                         decimals=3, show_weights=True)

rules_path = os.path.join(RESULTS, "cart_decision_rules.txt")
rules_file = open(rules_path, "w")
rules_file.write("DECISION TREE RULES (CART, trained on 455 rows)\n")
rules_file.write("Read each line as a yes/no question. A leaf shows the\n")
rules_file.write("class counts [benign, malignant] that reached it.\n\n")
rules_file.write(rules_text)
rules_file.close()
print("Saved results/cart_decision_rules.txt")

figure, axis = plt.subplots(figsize=(22, 11))
plot_tree(tree_model, feature_names=feature_names,
          class_names=["Benign", "Malignant"], filled=True,
          rounded=True, fontsize=7, ax=axis)
axis.set_title("Pruned CART decision tree (max_depth="
               + str(tree_model.get_depth()) + ")")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_cart_tree.png"), dpi=300)
plt.close()
print("Saved figures/fig_cart_tree.png")

# ---------------------------------------------------------------------
# Step 2: logistic regression as odds ratios
#
# The model sits inside a Pipeline, so the coefficients belong to the
# z-scored features. An odds ratio of 2.0 means that a one standard
# deviation rise in that feature doubles the odds of malignancy.
# ---------------------------------------------------------------------
logreg_pipeline = models["logreg"]
logreg_core = logreg_pipeline.named_steps["model"]
coefficients = logreg_core.coef_[0]

odds_rows = []
for position in range(len(feature_names)):
    coefficient = float(coefficients[position])
    odds_rows.append({
        "feature": feature_names[position],
        "standardised_coefficient": round(coefficient, 4),
        "odds_ratio": round(float(np.exp(coefficient)), 4),
        "direction": "raises malignancy odds" if coefficient > 0
                     else "lowers malignancy odds",
    })

odds = pd.DataFrame(odds_rows)
odds["abs_coefficient"] = odds["standardised_coefficient"].abs()
odds = odds.sort_values("abs_coefficient", ascending=False)
odds.to_csv(os.path.join(RESULTS, "logreg_odds_ratios.csv"), index=False)
print("Saved results/logreg_odds_ratios.csv")
print("Top three by absolute weight:",
      list(odds["feature"].head(3)))

# ---------------------------------------------------------------------
# Step 3: permutation importance on the test half
#
# Each feature's values are shuffled 30 times and the drop in malignant
# recall is recorded. A feature that matters a lot shows a large drop.
# ---------------------------------------------------------------------
permutation_frames = []
for model_name in ["logreg", "cart", "knn", "gnb", "svm"]:
    print("Permutation importance for", model_name, "...")
    outcome = permutation_importance(
        models[model_name], X_test, y_test,
        scoring="recall",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    frame = pd.DataFrame({
        "feature": feature_names,
        "model": model_name,
        "mean_recall_drop": outcome.importances_mean.round(5),
        "sd_recall_drop": outcome.importances_std.round(5),
    })
    permutation_frames.append(frame)

permutation = pd.concat(permutation_frames, ignore_index=True)
permutation.to_csv(os.path.join(RESULTS, "permutation_importance.csv"),
                   index=False)
print("Saved results/permutation_importance.csv")

# ---------------------------------------------------------------------
# Step 4: SHAP values
#
# Three different explainers are used, each matched to the model:
#   - LinearExplainer for logistic regression: exact and instant.
#   - TreeExplainer for CART: exact and instant.
#   - KernelExplainer for KNN, Gaussian Naive Bayes, the SVM and the
#     ensemble: model-agnostic but approximate, so the training half is
#     first summarised into a small number of k-means centroids to keep
#     the run time sensible.
# ---------------------------------------------------------------------
shap_by_model = {}

# Logistic regression, exact.
print("SHAP for logreg (LinearExplainer) ...")
scaler = logreg_pipeline.named_steps["scaler"]
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
linear_explainer = shap.LinearExplainer(logreg_core, X_train_scaled)
shap_by_model["logreg"] = np.array(linear_explainer.shap_values(X_test_scaled))

# Decision tree, exact.
print("SHAP for cart (TreeExplainer) ...")
tree_explainer = shap.TreeExplainer(tree_model)
tree_values = tree_explainer.shap_values(X_test)
tree_values = np.array(tree_values)
# TreeExplainer can return one array per class. Keep the malignant class.
if tree_values.ndim == 3:
    tree_values = tree_values[:, :, 1]
shap_by_model["cart"] = tree_values

# The remaining models, approximate.
background = shap.kmeans(X_train, BACKGROUND_CLUSTERS)
for model_name in ["knn", "gnb", "svm", "ensemble"]:
    print("SHAP for", model_name, "(KernelExplainer) ...")

    def malignant_probability(rows, fitted_model=models[model_name]):
        frame = pd.DataFrame(rows, columns=feature_names)
        return fitted_model.predict_proba(frame)[:, 1]

    kernel_explainer = shap.KernelExplainer(malignant_probability, background)
    values = kernel_explainer.shap_values(X_test, nsamples=KERNEL_SAMPLES,
                                          silent=True)
    shap_by_model[model_name] = np.array(values)

# Save the mean absolute SHAP value per feature per model.
shap_rows = []
for model_name in shap_by_model:
    values = shap_by_model[model_name]
    mean_absolute = np.abs(values).mean(axis=0)
    for position in range(len(feature_names)):
        shap_rows.append({
            "model": model_name,
            "feature": feature_names[position],
            "mean_abs_shap": round(float(mean_absolute[position]), 6),
        })
shap_long = pd.DataFrame(shap_rows)
shap_long.to_csv(os.path.join(RESULTS, "shap_mean_abs.csv"), index=False)
print("Saved results/shap_mean_abs.csv")

# ---------------------------------------------------------------------
# Step 5: rank consensus across the six models
#
# Rank 1 is the most important feature under that model. Three summaries of
# the six ranks are reported, because a single average can hide a feature
# that one model loves and the others ignore.
# ---------------------------------------------------------------------
rank_table = pd.DataFrame({"feature": feature_names})
for model_name in ["logreg", "cart", "knn", "gnb", "svm", "ensemble"]:
    mean_absolute = np.abs(shap_by_model[model_name]).mean(axis=0)
    # rank 1 = largest mean absolute SHAP value
    order = pd.Series(mean_absolute, index=feature_names).rank(
        ascending=False, method="average")
    rank_table[model_name + "_rank"] = order.values

rank_columns = [c for c in rank_table.columns if c.endswith("_rank")]
rank_table["mean_rank"] = rank_table[rank_columns].mean(axis=1).round(2)
rank_table["median_rank"] = rank_table[rank_columns].median(axis=1)
# geometric mean, which punishes a model that ranks a feature very low
rank_table["geometric_mean_rank"] = np.exp(
    np.log(rank_table[rank_columns]).mean(axis=1)).round(2)
rank_table = rank_table.sort_values("mean_rank")
rank_table.to_csv(os.path.join(RESULTS, "shap_consensus_ranks.csv"),
                  index=False)
print("Saved results/shap_consensus_ranks.csv")
print("Consensus top five features:", list(rank_table["feature"].head(5)))

# Spearman rank correlation between every pair of models.
model_list = ["logreg", "cart", "knn", "gnb", "svm", "ensemble"]
agreement = pd.DataFrame(index=model_list, columns=model_list, dtype=float)
for first in model_list:
    for second in model_list:
        rho, _ = spearmanr(rank_table[first + "_rank"],
                           rank_table[second + "_rank"])
        agreement.loc[first, second] = round(float(rho), 3)
agreement.to_csv(os.path.join(RESULTS, "shap_rank_agreement.csv"))
print("Saved results/shap_rank_agreement.csv")

off_diagonal = []
for i in range(len(model_list)):
    for j in range(i + 1, len(model_list)):
        off_diagonal.append(agreement.iloc[i, j])
print("Pairwise rank agreement: lowest", min(off_diagonal),
      "highest", max(off_diagonal),
      "average", round(float(np.mean(off_diagonal)), 3))

# ---------------------------------------------------------------------
# Step 6: figures
# ---------------------------------------------------------------------
# Beeswarm for the logistic regression, which is the baseline everything
# else is compared against.
plt.figure()
shap.summary_plot(shap_by_model["logreg"], X_test_scaled,
                  feature_names=feature_names, show=False, max_display=15)
plt.title("SHAP values, L2 logistic regression (test half)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_shap_beeswarm_logreg.png"), dpi=300)
plt.close()

# Consensus bar chart of the top twelve features by mean rank.
top_twelve = rank_table.head(12)
figure, axis = plt.subplots(figsize=(8, 6))
axis.barh(top_twelve["feature"][::-1], top_twelve["mean_rank"][::-1],
          color="#4C72B0")
axis.set_xlabel("Mean SHAP rank across six models (lower is more important)")
axis.set_title("Cross-model SHAP consensus, top twelve features")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_shap_consensus.png"), dpi=300)
plt.close()

# Agreement heatmap.
figure, axis = plt.subplots(figsize=(6.5, 5.5))
image = axis.imshow(agreement.values.astype(float), cmap="viridis",
                    vmin=0, vmax=1)
axis.set_xticks(range(len(model_list)))
axis.set_xticklabels(model_list, rotation=45, ha="right")
axis.set_yticks(range(len(model_list)))
axis.set_yticklabels(model_list)
for i in range(len(model_list)):
    for j in range(len(model_list)):
        axis.text(j, i, str(agreement.iloc[i, j]), ha="center", va="center",
                  color="white", fontsize=8)
figure.colorbar(image, ax=axis, shrink=0.8)
axis.set_title("Spearman agreement between SHAP rankings")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_shap_rank_agreement.png"), dpi=300)
plt.close()

# Waterfall plots for the ensemble's mistakes, plus one correct case each way.
ensemble_probability = models["ensemble"].predict_proba(X_test)[:, 1]
ensemble_predicted = (ensemble_probability >= 0.50).astype(int)

false_negative_rows = np.where((y_test == 1) & (ensemble_predicted == 0))[0]
false_positive_rows = np.where((y_test == 0) & (ensemble_predicted == 1))[0]
true_positive_rows = np.where((y_test == 1) & (ensemble_predicted == 1))[0]
true_negative_rows = np.where((y_test == 0) & (ensemble_predicted == 0))[0]

cases_to_draw = []
for row in false_negative_rows:
    cases_to_draw.append(("false_negative", int(row)))
for row in false_positive_rows:
    cases_to_draw.append(("false_positive", int(row)))
if len(true_positive_rows) > 0:
    cases_to_draw.append(("true_positive", int(true_positive_rows[0])))
if len(true_negative_rows) > 0:
    cases_to_draw.append(("true_negative", int(true_negative_rows[0])))

print("Drawing", len(cases_to_draw), "waterfall plots for the ensemble")
base_value = float(np.mean(models["ensemble"].predict_proba(X_train)[:, 1]))

for case_label, row_index in cases_to_draw:
    single = shap.Explanation(
        values=shap_by_model["ensemble"][row_index],
        base_values=base_value,
        data=X_test.iloc[row_index].values,
        feature_names=feature_names,
    )
    plt.figure()
    shap.plots.waterfall(single, max_display=12, show=False)
    plt.title("Ensemble, test row " + str(row_index) + " (" + case_label
              + "), P(malignant) = "
              + str(round(float(ensemble_probability[row_index]), 3)))
    plt.tight_layout()
    plt.savefig(os.path.join(
        FIGURES, "fig_waterfall_" + case_label + "_row" + str(row_index) + ".png"),
        dpi=300, bbox_inches="tight")
    plt.close()

# Save the SHAP values of the ensemble so the Streamlit app can show a
# waterfall instantly instead of recomputing KernelSHAP on every click.
cache = {
    "feature_names": feature_names,
    "base_value": base_value,
    "shap_values": shap_by_model["ensemble"],
    "probabilities": ensemble_probability,
    "true_labels": y_test,
}
joblib.dump(cache, os.path.join(MODELS, "shap_cache_ensemble.joblib"))
print("Saved models_or_framework/shap_cache_ensemble.joblib")

print("Step 5 finished.")
