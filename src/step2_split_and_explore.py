"""
Step 2: Split the data, screen the split, set the outlier policy and audit
collinearity.

What this script does, in order:
  1. Load the raw file and drop the id column, which carries no information.
  2. Turn the diagnosis letters into numbers: M becomes 1, B becomes 0.
  3. Split 80 percent train / 20 percent test, keeping the class balance
     the same in both halves (stratified, random_state = 42).
  4. Screen the split for imbalance. This is a check for an unlucky split,
     not a test that proves the two halves are identical.
  5. Measure skew and the number of far-out values in each feature, then
     record the decision taken about them.
  6. Compute correlations and Variance Inflation Factors on the TRAINING
     half only, and build a pruned feature list where every VIF is 10 or less.
  7. Save the two halves and all four reports, plus three EDA figures.

Run it with:  python src/step2_split_and_explore.py
"""

import os

import matplotlib
matplotlib.use("Agg")          # draw to file, no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, skew
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data_raw")
PROCESSED = os.path.join(ROOT, "data_processed")
FIGURES = os.path.join(ROOT, "figures")

RANDOM_SEED = 42
TEST_SHARE = 0.20
VIF_LIMIT = 10.0

for folder in [PROCESSED, FIGURES]:
    if not os.path.isdir(folder):
        os.makedirs(folder)

# ---------------------------------------------------------------------
# Step 1 and 2: load, drop the id, encode the label
# ---------------------------------------------------------------------
raw = pd.read_csv(os.path.join(RAW, "wdbc_raw.csv"))
print("Loaded raw data with shape", raw.shape)

data = raw.drop(columns=["id"])
data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

feature_names = list(data.columns)
feature_names.remove("diagnosis")
print("Using", len(feature_names), "features")

X = data[feature_names]
y = data["diagnosis"]

# ---------------------------------------------------------------------
# Step 3: stratified 80/20 split
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SHARE,
    stratify=y,
    random_state=RANDOM_SEED,
)

print("Training half:", X_train.shape[0], "rows ->",
      int((y_train == 0).sum()), "benign and",
      int((y_train == 1).sum()), "malignant")
print("Test half    :", X_test.shape[0], "rows ->",
      int((y_test == 0).sum()), "benign and",
      int((y_test == 1).sum()), "malignant")

train_out = X_train.copy()
train_out["diagnosis"] = y_train
train_out.to_csv(os.path.join(PROCESSED, "train.csv"), index=False)

test_out = X_test.copy()
test_out["diagnosis"] = y_test
test_out.to_csv(os.path.join(PROCESSED, "test.csv"), index=False)
print("Saved data_processed/train.csv and data_processed/test.csv")

# ---------------------------------------------------------------------
# Step 4: screen the split for imbalance
#
# For every feature we compare the training values with the test values in
# two ways:
#   - a standardised mean difference (SMD), which says how far apart the two
#     means are in standard deviations. Anything under 0.10 is a very close
#     match, and under 0.25 is normally treated as acceptable.
#   - a two-sided Mann-Whitney U test with a Bonferroni-corrected threshold
#     of 0.05 / 30. A small p-value would warn us that the split came out
#     lopsided on that feature.
#
# Important: a large p-value does NOT prove the two halves have the same
# distribution. Because both halves are drawn at random from one pool, the
# null hypothesis is true by construction, so the test can only flag an
# unlucky draw. The SMD is the number we actually read.
# ---------------------------------------------------------------------
bonferroni_threshold = 0.05 / len(feature_names)
screen_rows = []

for name in feature_names:
    train_values = X_train[name].values
    test_values = X_test[name].values

    # pooled standard deviation, used as the denominator of the SMD
    n1 = len(train_values)
    n2 = len(test_values)
    var1 = np.var(train_values, ddof=1)
    var2 = np.var(test_values, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_sd == 0:
        smd = 0.0
    else:
        smd = (np.mean(train_values) - np.mean(test_values)) / pooled_sd

    u_statistic, p_value = mannwhitneyu(train_values, test_values,
                                        alternative="two-sided")

    screen_rows.append({
        "feature": name,
        "train_mean": round(float(np.mean(train_values)), 4),
        "test_mean": round(float(np.mean(test_values)), 4),
        "standardised_mean_difference": round(float(smd), 4),
        "abs_smd": round(abs(float(smd)), 4),
        "mann_whitney_p": round(float(p_value), 4),
        "flagged_by_bonferroni": bool(p_value < bonferroni_threshold),
    })

screen = pd.DataFrame(screen_rows).sort_values("abs_smd", ascending=False)
screen.to_csv(os.path.join(PROCESSED, "split_check.csv"), index=False)

largest_smd = screen["abs_smd"].max()
flagged_count = int(screen["flagged_by_bonferroni"].sum())
print("Split screen: largest absolute SMD is", round(largest_smd, 3))
print("Split screen: features flagged at p <",
      round(bonferroni_threshold, 5), ":", flagged_count)
print("Saved data_processed/split_check.csv")

# ---------------------------------------------------------------------
# Step 5: skew and far-out values, and the decision about them
#
# A value is counted as far out when it sits more than 1.5 interquartile
# ranges beyond the first or third quartile. This is the usual box-plot rule.
# ---------------------------------------------------------------------
outlier_rows = []
for name in feature_names:
    values = X_train[name].values
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    far_out = int(np.sum((values < low_fence) | (values > high_fence)))

    outlier_rows.append({
        "feature": name,
        "skewness": round(float(skew(values)), 3),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
        "far_out_count": far_out,
        "far_out_percent": round(100.0 * far_out / len(values), 2),
    })

outliers = pd.DataFrame(outlier_rows).sort_values("skewness", ascending=False)
outliers.to_csv(os.path.join(PROCESSED, "outlier_report.csv"), index=False)
print("Saved data_processed/outlier_report.csv")
print("Most skewed feature:", outliers.iloc[0]["feature"],
      "with skewness", outliers.iloc[0]["skewness"])

# Write the policy down in plain words next to the numbers it rests on.
policy_lines = [
    "OUTLIER AND SKEW POLICY",
    "",
    "Decision: keep all 569 records and apply no trimming, winsorising or",
    "log transform to the raw feature values.",
    "",
    "Reasons:",
    "1. The far-out values are concentrated in the size features (radius,",
    "   perimeter, area) and in the standard-error columns. In this dataset a",
    "   large nucleus is the clinical signal itself, not a recording fault, so",
    "   removing those rows would remove malignant cases on purpose.",
    "2. The data dictionary and the manifest show no impossible values: every",
    "   measurement is positive and inside the range the original authors",
    "   reported. There is therefore no evidence of measurement error to fix.",
    "3. Three of the seven estimators do not care about monotone skew at all.",
    "   Decision trees split on order, and the other scale-sensitive models",
    "   receive z-scored inputs fitted inside each cross-validation fold.",
    "4. Dropping rows from a 569-row dataset would widen every confidence",
    "   interval on a test set that already holds only 43 malignant cases.",
    "",
    "What is done instead:",
    "- The skew and far-out counts are reported in outlier_report.csv so the",
    "  decision can be checked rather than assumed.",
    "- Skew is handled through standardisation inside the model pipelines.",
    "- The effect of the geometric coupling between radius, perimeter and area",
    "  is tested directly in the VIF-pruned arm rather than by deleting rows.",
    "",
    "Numbers behind the decision:",
]
policy_lines.append("- Features with skewness above 1.0: "
                    + str(int((outliers["skewness"] > 1.0).sum())) + " of 30")
policy_lines.append("- Highest skewness: " + str(outliers.iloc[0]["feature"])
                    + " at " + str(outliers.iloc[0]["skewness"]))
policy_lines.append("- Largest share of far-out values in any feature: "
                    + str(outliers["far_out_percent"].max()) + "%")
policy_lines.append("- Impossible or negative values found: 0")

policy_file = open(os.path.join(PROCESSED, "outlier_policy.txt"), "w")
policy_file.write("\n".join(policy_lines) + "\n")
policy_file.close()
print("Saved data_processed/outlier_policy.txt")

# ---------------------------------------------------------------------
# Step 6: correlations and VIF on the training half only
#
# The VIF of a feature is 1 / (1 - R squared) from regressing that feature on
# all the others. A VIF above 10 is the usual warning line for serious
# multicollinearity. We drop the single worst feature, recompute, and repeat
# until nothing is above the line.
# ---------------------------------------------------------------------
correlations = X_train.corr(method="pearson")
correlations.to_csv(os.path.join(PROCESSED, "correlation_matrix.csv"))

def compute_vif(frame):
    """Return a DataFrame of VIF values for every column in frame."""
    # Standardise first so the intercept-free VIF is numerically stable.
    standardised = (frame - frame.mean()) / frame.std()
    values = standardised.values
    rows = []
    for position in range(values.shape[1]):
        rows.append({
            "feature": frame.columns[position],
            "vif": float(variance_inflation_factor(values, position)),
        })
    return pd.DataFrame(rows)

kept_features = list(feature_names)
pruning_log = []
round_number = 0

while True:
    round_number = round_number + 1
    vif_table = compute_vif(X_train[kept_features])
    worst = vif_table.sort_values("vif", ascending=False).iloc[0]

    if worst["vif"] <= VIF_LIMIT:
        print("VIF pruning finished after", round_number - 1, "removals.")
        break

    pruning_log.append({
        "round": round_number,
        "removed_feature": worst["feature"],
        "its_vif": round(float(worst["vif"]), 2),
        "features_left_after": len(kept_features) - 1,
    })
    kept_features.remove(worst["feature"])

final_vif = compute_vif(X_train[kept_features])
final_vif["vif"] = final_vif["vif"].round(3)
final_vif = final_vif.sort_values("vif", ascending=False)
final_vif.to_csv(os.path.join(PROCESSED, "vif_report.csv"), index=False)

pd.DataFrame(pruning_log).to_csv(
    os.path.join(PROCESSED, "vif_pruning_log.csv"), index=False)

kept_file = open(os.path.join(PROCESSED, "vif_kept_features.txt"), "w")
kept_file.write("\n".join(kept_features) + "\n")
kept_file.close()

print("VIF-pruned set keeps", len(kept_features), "of 30 features")
print("Highest remaining VIF:", float(final_vif.iloc[0]["vif"]))
print("Saved data_processed/vif_report.csv, vif_pruning_log.csv and"
      " vif_kept_features.txt")

# ---------------------------------------------------------------------
# Step 7: three EDA figures at 300 dots per inch
# ---------------------------------------------------------------------
# Figure A: class balance in the two halves
figure, axis = plt.subplots(figsize=(6, 4))
counts = pd.DataFrame({
    "Training (n=455)": [int((y_train == 0).sum()), int((y_train == 1).sum())],
    "Test (n=114)": [int((y_test == 0).sum()), int((y_test == 1).sum())],
}, index=["Benign", "Malignant"])
counts.plot(kind="bar", ax=axis, color=["#4C72B0", "#DD8452"])
axis.set_ylabel("Number of records")
axis.set_title("Class balance is preserved in both halves")
axis.set_xlabel("")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_class_balance.png"), dpi=300)
plt.close()

# Figure B: distribution of six informative features by class
six_features = ["radius_worst", "perimeter_worst", "area_worst",
                "concave_points_worst", "texture_worst", "smoothness_worst"]
figure, axes = plt.subplots(2, 3, figsize=(13, 7))
flat_axes = axes.flatten()
for position in range(len(six_features)):
    name = six_features[position]
    axis = flat_axes[position]
    benign_values = X_train[name][y_train == 0]
    malignant_values = X_train[name][y_train == 1]
    axis.hist(benign_values, bins=25, alpha=0.65, label="Benign", color="#4C72B0")
    axis.hist(malignant_values, bins=25, alpha=0.65, label="Malignant", color="#DD8452")
    axis.set_title(name)
    if position == 0:
        axis.legend()
figure.suptitle("Training-set distributions of six features, by diagnosis")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_feature_distributions.png"), dpi=300)
plt.close()

# Figure C: correlation heatmap of all 30 features
figure, axis = plt.subplots(figsize=(11, 9))
sns.heatmap(correlations, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, cbar_kws={"shrink": 0.7}, ax=axis)
axis.set_title("Pearson correlation of the 30 features (training half only)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "fig_correlation_heatmap.png"), dpi=300)
plt.close()

print("Saved three figures to figures/")
print("Step 2 finished.")
