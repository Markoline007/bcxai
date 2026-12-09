"""
Streamlit prototype for the S26.CAI 7100 end-of-semester project.

This is an academic demonstration. It shows what the trained models predict
for a record and which feature values pushed that prediction. It is not a
diagnostic tool and must never be used to make a decision about a patient.

Start it with:  streamlit run src/app.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Put the folder holding this file on the import path, so that
# your_data_tab.py (which sits next to app.py) is found however the app is
# started: locally, on a hosting service or in a test.
sys.path.insert(0, HERE)
import your_data_tab  # noqa: E402

PROCESSED = os.path.join(ROOT, "data_processed")
MODELS = os.path.join(ROOT, "models_or_framework")
RESULTS = os.path.join(ROOT, "results")

MODEL_LABELS = {
    "logreg": "L2 Logistic Regression (baseline, glass box)",
    "cart": "Decision Tree, CART",
    "knn": "K-Nearest Neighbours",
    "gnb": "Gaussian Naive Bayes",
    "svm": "Support Vector Machine",
    "ensemble": "Calibrated Soft-Voting Ensemble",
}

st.set_page_config(page_title="Explainable AI for Breast Cancer Classification",
                   layout="wide")


# ---------------------------------------------------------------------
# Loading. The cache decorator means the files are read once per session
# instead of on every slider move.
# ---------------------------------------------------------------------
@st.cache_resource
def load_models():
    loaded = {}
    for short_name in MODEL_LABELS:
        path = os.path.join(MODELS, "model_all30_" + short_name + ".joblib")
        loaded[short_name] = joblib.load(path)
    return loaded


@st.cache_data
def load_tables():
    train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
    test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
    table4 = pd.read_csv(os.path.join(RESULTS, "table4_primary_results.csv"))
    return train, test, table4


@st.cache_resource
def load_shap_cache():
    path = os.path.join(MODELS, "shap_cache_ensemble.joblib")
    if os.path.exists(path):
        return joblib.load(path)
    return None


models = load_models()
train, test, table4 = load_tables()
shap_cache = load_shap_cache()

feature_names = list(train.columns)
feature_names.remove("diagnosis")

# ---------------------------------------------------------------------
# The disclaimer. It appears at the top of every page and again on every
# prediction card further down, because that is the one thing a visitor
# must not miss.
# ---------------------------------------------------------------------
DISCLAIMER = (
    "**Academic prototype, not a clinical tool.** This application was built "
    "for an MSc coursework project at UTAMU using the public Wisconsin "
    "Diagnostic Breast Cancer benchmark, which was collected at a single "
    "United States institution in the 1990s. It has never been validated on "
    "patient data from Uganda or anywhere else. Do not use it to diagnose, "
    "screen or triage any person."
)
st.error(DISCLAIMER)

st.title("Explainable AI for Breast Cancer Classification")
st.caption("Wisconsin Diagnostic Breast Cancer benchmark, 569 records, "
           "30 nuclear measurements. MSc Artificial Intelligence and Data "
           "Science, Universal Technology and Management University.")

tab_predict, tab_results, tab_about, tab_your_data = st.tabs(
    ["Predict and explain", "Model results", "About this project",
     "Try your own data"])

# =====================================================================
# Tab 1: predict and explain
# =====================================================================
with tab_predict:
    left_column, right_column = st.columns([1, 1.4])

    with left_column:
        st.subheader("1. Choose a record")

        input_mode = st.radio(
            "Where should the 30 measurements come from?",
            ["A real held-out test record", "Move the sliders myself"],
        )

        if input_mode == "A real held-out test record":
            # Label each test row so an examiner can go straight to a
            # malignant case or to one the ensemble got wrong.
            ensemble_probability = models["ensemble"].predict_proba(
                test[feature_names])[:, 1]
            ensemble_prediction = (ensemble_probability >= 0.5).astype(int)

            row_labels = []
            for position in range(len(test)):
                truth = "malignant" if test["diagnosis"].iloc[position] == 1 \
                    else "benign"
                correct = "correct" if \
                    ensemble_prediction[position] == test["diagnosis"].iloc[position] \
                    else "MISSED by the ensemble"
                row_labels.append("Row " + str(position) + " - actually "
                                  + truth + ", " + correct)

            chosen_label = st.selectbox("Test record", row_labels)
            chosen_row = row_labels.index(chosen_label)
            record = test[feature_names].iloc[[chosen_row]].copy()
            true_label = int(test["diagnosis"].iloc[chosen_row])
        else:
            st.caption("Sliders are bounded by the smallest and largest value "
                       "seen in the training half, so no impossible record "
                       "can be built.")
            chosen_row = None
            true_label = None
            slider_values = {}
            # Only the six features that the consensus ranking put first are
            # exposed as sliders. The rest stay at the training median so the
            # record remains realistic.
            headline_features = ["area_worst", "perimeter_worst",
                                 "radius_worst", "texture_worst",
                                 "concave_points_worst", "concavity_mean"]
            for name in headline_features:
                low = float(train[name].min())
                high = float(train[name].max())
                middle = float(train[name].median())
                slider_values[name] = st.slider(name, low, high, middle)

            record = pd.DataFrame([train[feature_names].median()])
            for name in slider_values:
                record[name] = slider_values[name]
            record = record[feature_names]

        st.subheader("2. Choose a model and a threshold")
        chosen_model_label = st.selectbox(
            "Model", [MODEL_LABELS[k] for k in MODEL_LABELS])
        chosen_model_key = None
        for key in MODEL_LABELS:
            if MODEL_LABELS[key] == chosen_model_label:
                chosen_model_key = key

        threshold = st.slider(
            "Decision threshold for calling a record malignant",
            0.05, 0.95, 0.50, 0.05,
            help="Lowering the threshold catches more malignant cases but "
                 "raises the number of false alarms.")

    with right_column:
        st.subheader("3. Prediction")

        model = models[chosen_model_key]
        probability = float(model.predict_proba(record)[:, 1][0])
        predicted_label = 1 if probability >= threshold else 0

        metric_columns = st.columns(3)
        metric_columns[0].metric("P(malignant)", str(round(probability, 3)))
        metric_columns[1].metric("Prediction at this threshold",
                                 "Malignant" if predicted_label == 1
                                 else "Benign")
        if true_label is None:
            metric_columns[2].metric("Recorded diagnosis", "not applicable")
        else:
            metric_columns[2].metric("Recorded diagnosis",
                                     "Malignant" if true_label == 1
                                     else "Benign")

        st.warning("Reminder: " + DISCLAIMER)

        if true_label is not None and predicted_label != true_label:
            if true_label == 1:
                st.error("This is a missed malignancy at the chosen "
                         "threshold. In a screening setting this is the "
                         "costly kind of error.")
            else:
                st.info("This is a false alarm at the chosen threshold.")

        st.subheader("4. Why the model said that")

        if chosen_model_key == "cart":
            st.markdown("**Exact decision path through the tree**")
            tree = model
            path = tree.decision_path(record)
            node_ids = path.indices
            left_children = tree.tree_.children_left
            thresholds = tree.tree_.threshold
            feature_indexes = tree.tree_.feature

            path_lines = []
            for node in node_ids:
                if left_children[node] == -1:
                    continue      # a leaf has no question
                name = feature_names[feature_indexes[node]]
                cut = thresholds[node]
                value = float(record[name].iloc[0])
                if value <= cut:
                    path_lines.append(name + " = " + str(round(value, 3))
                                      + " is at or below " + str(round(cut, 3))
                                      + "  ->  go left")
                else:
                    path_lines.append(name + " = " + str(round(value, 3))
                                      + " is above " + str(round(cut, 3))
                                      + "  ->  go right")
            st.code("\n".join(path_lines))
            st.caption("This is the model's own logic, not an approximation "
                       "of it.")

        elif chosen_model_key == "logreg":
            st.markdown("**Standardised odds ratios, largest first**")
            odds_path = os.path.join(RESULTS, "logreg_odds_ratios.csv")
            odds = pd.read_csv(odds_path)
            st.dataframe(odds.head(10)[["feature", "standardised_coefficient",
                                        "odds_ratio", "direction"]],
                         width="stretch")
            st.caption("An odds ratio of 2.0 means a one standard deviation "
                       "rise in that feature doubles the odds of malignancy. "
                       "These weights are split between radius, perimeter and "
                       "area because those three move together.")

        else:
            st.markdown("**Cross-model SHAP consensus**")
            consensus_path = os.path.join(RESULTS, "shap_consensus_ranks.csv")
            consensus = pd.read_csv(consensus_path)
            st.dataframe(consensus.head(10)[["feature", "mean_rank",
                                             "median_rank",
                                             "geometric_mean_rank"]],
                         width="stretch")
            st.caption("Rank 1 is the most important feature. KernelSHAP is "
                       "too slow to recompute live, so the cached ranking "
                       "from step 5 is shown instead of a fresh local "
                       "explanation for this model.")

        # A cached waterfall for the ensemble on real test rows.
        if (chosen_model_key == "ensemble" and shap_cache is not None
                and chosen_row is not None):
            st.markdown("**Local SHAP contributions for this record**")
            contributions = pd.DataFrame({
                "feature": shap_cache["feature_names"],
                "shap_value": shap_cache["shap_values"][chosen_row],
                "value_in_this_record": record.iloc[0].values,
            })
            contributions["size"] = contributions["shap_value"].abs()
            contributions = contributions.sort_values("size", ascending=False)
            st.dataframe(contributions.head(10)[
                ["feature", "value_in_this_record", "shap_value"]],
                width="stretch")
            st.caption("A positive SHAP value pushed this record towards "
                       "malignant; a negative one pushed it towards benign. "
                       "Base rate for the ensemble is "
                       + str(round(shap_cache["base_value"], 3)) + ".")

        st.markdown("**The 30 measurements used**")
        st.dataframe(record.T.rename(columns={record.index[0]: "value"}),
                     height=260, width="stretch")

# =====================================================================
# Tab 2: results
# =====================================================================
with tab_results:
    st.subheader("Primary results on the held-out test half (n = 114)")
    st.caption("72 benign and 42 malignant records. The test half was read "
               "once, after every setting was frozen. Intervals are 95 per "
               "cent percentile bootstrap intervals from 2000 stratified "
               "resamples.")
    st.dataframe(table4, width="stretch")

    error_path = os.path.join(RESULTS, "table5_error_robustness.csv")
    if os.path.exists(error_path):
        st.subheader("Errors, thresholds and robustness")
        st.caption("The primary comparison is malignant recall on the "
                   "30-feature set at threshold 0.50. Everything else here "
                   "is a pre-specified secondary or sensitivity analysis. "
                   "The six McNemar p-values carry Holm's correction.")
        st.dataframe(pd.read_csv(error_path), width="stretch")

    agreement_path = os.path.join(RESULTS, "shap_rank_agreement.csv")
    if os.path.exists(agreement_path):
        st.subheader("How far the six models agree about the features")
        st.caption("Spearman rank correlation between the SHAP rankings of "
                   "each pair of models. Values well below 1.0 mean the "
                   "explanation depends on which model produced it.")
        st.dataframe(pd.read_csv(agreement_path, index_col=0),
                     width="stretch")

# =====================================================================
# Tab 3: about
# =====================================================================
with tab_about:
    st.subheader("What this project does")
    st.markdown(
        "Seven estimators are compared on the Wisconsin Diagnostic Breast "
        "Cancer benchmark: two baselines, four standalone classifiers drawn "
        "from different branches of artificial intelligence, and a calibrated "
        "soft-voting ensemble. Each is judged on how many malignant records "
        "it finds, how trustworthy its probabilities are, and whether its "
        "reasoning can be inspected."
    )
    st.subheader("Where the data came from")
    manifest_path = os.path.join(ROOT, "data_raw", "data_manifest.txt")
    if os.path.exists(manifest_path):
        manifest_file = open(manifest_path)
        st.code(manifest_file.read())
        manifest_file.close()

    st.subheader("Limits of this work")
    st.markdown(
        "- The records come from one United States institution in the 1990s "
        "and are used here only as a reproducible benchmark.\n"
        "- The test half holds 42 malignant records, so one case moves recall "
        "by about 2.4 percentage points. That is why every headline number "
        "carries a bootstrap interval.\n"
        "- SHAP and permutation importance describe what a model relied on. "
        "They do not establish a biological cause.\n"
        "- Radius, perimeter and area are geometrically locked together, so "
        "credit for a prediction can shift between them without the "
        "prediction changing. The VIF-pruned arm exists to test that."
    )

# =====================================================================
# Tab 4: try your own data
# =====================================================================
with tab_your_data:
    your_data_tab.show(os.path.join(ROOT, "data_raw", "wdbc_raw.csv"))
