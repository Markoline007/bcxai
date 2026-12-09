"""
Checks for src/your_data.py. Run from the repository root with:

    python tests/test_your_data.py

No test framework is needed. Each check prints one line and the script stops
with an error message if any check fails.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import your_data  # noqa: E402

passed = 0


def check(description, condition):
    global passed
    if not condition:
        print("FAILED: " + description)
        sys.exit(1)
    passed += 1
    print("ok  " + description)


# ---------------------------------------------------------------------
# 1. The WDBC file should give the same answers as steps 2 to 4.
# ---------------------------------------------------------------------
raw = pd.read_csv(os.path.join(ROOT, "data_raw", "wdbc_raw.csv"))
candidates = your_data.find_outcome_candidates(raw)
check("diagnosis is offered as an outcome column", "diagnosis" in candidates)

check("the rarer value (M, malignant) is offered first",
      your_data.rarer_value(raw, "diagnosis") == "M")

prepared = your_data.prepare_data(raw, "diagnosis", "M")
check("no errors on the WDBC file", prepared["errors"] == [])
check("id column is dropped and 30 features remain",
      prepared["X"].shape == (569, 30))
check("212 malignant records are marked positive", int(prepared["y"].sum()) == 212)

output = your_data.run_models(prepared["X"], prepared["y"],
                              ["logreg", "cart", "knn", "gnb", "svm"])
check("split sizes match step 2 (455 train, 114 test)",
      len(output["X_train"]) == 455 and len(output["X_test"]) == 114)
check("test half holds 42 malignant records", int(output["y_test"].sum()) == 42)

# Missed malignancies in Table 4 (threshold 0.50).
expected_missed = {"logreg": 2, "cart": 6, "knn": 6, "gnb": 7, "svm": 3}
for key in expected_missed:
    probability = output["models"][key]["test_probability"]
    scores = your_data.score_at_threshold(output["y_test"], probability, 0.5)
    check(key + " misses " + str(expected_missed[key]) + " malignant records "
          "exactly as in Table 4 (got " + str(scores["fn"]) + ")",
          scores["fn"] == expected_missed[key])

# Compare every point estimate with Table 4.
table4 = pd.read_csv(os.path.join(ROOT, "results",
                                  "table4_primary_results.csv"))
row_names = {"logreg": "Baseline 2", "cart": "Model 1", "knn": "Model 2",
             "gnb": "Model 3", "svm": "Model 4"}


def first_number(cell):
    return float(str(cell).split(" ")[0])


for key in row_names:
    row = table4[table4["Model"].str.startswith(row_names[key])].iloc[0]
    probability = output["models"][key]["test_probability"]
    scores = your_data.score_at_threshold(output["y_test"], probability, 0.5)
    free = your_data.threshold_free_scores(output["y_test"], probability)
    mine = {
        "recall": scores["recall"], "precision": scores["precision"],
        "f1": scores["f1"], "mcc": scores["mcc"], "accuracy": scores["accuracy"],
        "roc_auc": free["roc_auc"], "brier": free["brier"]}
    theirs = {
        "recall": first_number(row["Test malignant recall (95% CI)"]),
        "precision": float(row["Test precision"]),
        "f1": float(row["Test F1"]), "mcc": float(row["Test MCC"]),
        "accuracy": first_number(row["Test accuracy (95% CI)"]),
        "roc_auc": first_number(row["Test ROC-AUC (95% CI)"]),
        "brier": float(row["Test Brier"])}
    worst = max(abs(round(mine[k], 3) - theirs[k]) for k in mine)
    check(key + " matches Table 4 on recall, precision, F1, MCC, accuracy, "
          "AUC and Brier (largest gap " + str(round(worst, 4)) + ")",
          worst < 0.0011)

# ---------------------------------------------------------------------
# 2. Scores and intervals
# ---------------------------------------------------------------------
y_demo = np.array([1, 1, 1, 1, 0, 0, 0, 0])
p_perfect = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1])
perfect = your_data.score_at_threshold(y_demo, p_perfect, 0.5)
check("perfect predictions give recall 1 and precision 1",
      perfect["recall"] == 1.0 and perfect["precision"] == 1.0)
low, high = your_data.bootstrap_recall_interval(y_demo, p_perfect, 0.5)
check("interval around perfect recall is [1, 1]", low == 1.0 and high == 1.0)

p_never = np.zeros(8)
never = your_data.score_at_threshold(y_demo, p_never, 0.5)
check("a model that never predicts positive scores 0, not a crash",
      never["recall"] == 0.0 and never["precision"] == 0.0 and never["f1"] == 0.0)

low, high = your_data.bootstrap_recall_interval(
    output["y_test"], output["models"]["logreg"]["test_probability"], 0.5)
check("logistic regression interval contains its recall",
      low <= 40 / 42 <= high)

check("majority-class accuracy of the WDBC test half is 63.16 per cent",
      abs(your_data.majority_class_accuracy(output["y_test"]) - 72 / 114) < 1e-9)

# ---------------------------------------------------------------------
# 3. Explanations
# ---------------------------------------------------------------------
table = your_data.permutation_table(output["models"]["logreg"]["fitted"],
                                    output["X_test"], output["y_test"])
check("permutation table has one row per feature", len(table) == 30)
rules = your_data.tree_rules(output["models"]["cart"]["fitted"],
                             prepared["X"].columns)
check("tree rules come back as text", "class" in rules)

# ---------------------------------------------------------------------
# 4. Messy files
# ---------------------------------------------------------------------
rng = np.random.default_rng(1)
n = 200
messy = pd.DataFrame({
    "patient_id": np.arange(n),
    "age": rng.normal(50, 10, n),
    "score": rng.normal(0, 1, n),
    "city": rng.choice(["Gulu", "Kampala"], n),
    "constant": 7,
    "mostly_empty": np.where(rng.random(n) < 0.8, np.nan, 1.0),
    "has_gaps": np.where(rng.random(n) < 0.1, np.nan, rng.normal(0, 1, n)),
    "outcome": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
})
messy.loc[3, "score"] = np.inf
prepared = your_data.prepare_data(messy, "outcome", "yes")
check("messy file is accepted", prepared["errors"] == [])
check("id, text, constant and mostly-empty columns are dropped",
      list(prepared["X"].columns) == ["age", "score", "has_gaps"])
check("notes explain what was dropped", len(prepared["notes"]) >= 4)
messy_run = your_data.run_models(prepared["X"], prepared["y"], ["logreg"])
check("a file with gaps and an infinite value still trains",
      messy_run["models"]["logreg"]["test_probability"].shape[0] == 40)

numeric_outcome = messy.copy()
numeric_outcome["outcome"] = (numeric_outcome["outcome"] == "yes").astype(int)
check("a 0/1 outcome column is offered",
      "outcome" in your_data.find_outcome_candidates(numeric_outcome))
check("positive value '1' is read correctly",
      your_data.prepare_data(numeric_outcome, "outcome", "1")["y"].sum()
      == (messy["outcome"] == "yes").sum())

three_classes = messy.copy()
three_classes["outcome"] = rng.choice(["a", "b", "c"], n)
check("a three-class column is not offered as an outcome",
      "outcome" not in your_data.find_outcome_candidates(three_classes))

tiny = messy.head(20)
check("a 20-row file is refused",
      len(your_data.prepare_data(tiny, "outcome", "yes")["errors"]) > 0)

rare = messy.copy()
rare["outcome"] = "no"
rare.loc[:4, "outcome"] = "yes"
check("only 5 positive rows is refused",
      len(your_data.prepare_data(rare, "outcome", "yes")["errors"]) > 0)

big = pd.concat([messy] * 30, ignore_index=True)
check("a file over the row limit is refused",
      len(your_data.prepare_data(big, "outcome", "yes")["errors"]) > 0)

only_text = messy[["city", "outcome"]]
check("a file with no numeric feature is refused",
      len(your_data.prepare_data(only_text, "outcome", "yes")["errors"]) > 0)

print("\nAll " + str(passed) + " checks passed.")
