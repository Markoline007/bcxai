"""
Page layout for the "Try your own data" tab.

Every calculation lives in your_data.py. This file only decides what appears
on the page and in which order, so the steps on screen match the steps of the
project: file, outcome, checks, models, results, explanation.
"""

import io

import pandas as pd
import streamlit as st

import your_data

PRIVACY_NOTICE = (
    "**Do not upload real patient data or anything confidential.** This is a "
    "public demonstration. The app code does not save your file, but it runs "
    "on shared hosting that this project does not control. Use public "
    "benchmark data or invented data."
)

PURPOSE_NOTICE = (
    "Academic demonstration of the same workflow used in this project. The "
    "scores describe the uploaded file only. They say nothing about any "
    "person and must not be used to make a decision about one."
)


def read_csv_file(file_bytes):
    """Read a CSV, guessing the separator. Try UTF-8 first, then Latin-1."""
    try:
        return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python",
                           encoding="latin-1")


def show(example_path):
    st.subheader("Run the same workflow on your own data")
    st.markdown(
        "Upload a CSV file that has **one yes/no outcome column**. The app "
        "checks the file, splits it once into training and test halves, "
        "tunes the models you pick on the training half only, scores the "
        "test half once, and shows which columns each model relied on."
    )
    st.warning(PRIVACY_NOTICE)

    # -----------------------------------------------------------------
    # Step 1: the file
    # -----------------------------------------------------------------
    st.markdown("#### 1. Choose a file")
    uploaded = st.file_uploader("CSV file, up to 10 MB", type=["csv"])
    use_example = st.checkbox("Use the project's own WDBC file as an example")

    df = None
    source_name = ""
    if uploaded is not None:
        try:
            df = read_csv_file(uploaded.getvalue())
            source_name = uploaded.name
        except Exception as problem:
            st.error("This file could not be read as a CSV: " + str(problem))
            return
    elif use_example:
        df = pd.read_csv(example_path)
        source_name = "wdbc_raw.csv (project example)"

    if df is None:
        st.info("Upload a file, or tick the example box, to begin.")
        return

    st.caption(source_name + ": " + str(df.shape[0]) + " rows and "
               + str(df.shape[1]) + " columns. First five rows:")
    st.dataframe(df.head(5), width="stretch")

    # -----------------------------------------------------------------
    # Step 2: which column is the outcome, and which value is the one to catch
    # -----------------------------------------------------------------
    st.markdown("#### 2. Choose the outcome")
    candidates = your_data.find_outcome_candidates(df)
    if len(candidates) == 0:
        st.error("No column with exactly two distinct values was found. This "
                 "demo handles yes/no outcomes only.")
        return

    outcome = st.selectbox("Outcome column", candidates,
                           key="outcome_" + source_name)
    values = your_data.distinct_values(df, outcome)
    positive = st.selectbox(
        "Which value is the one you most want to catch?", values,
        index=values.index(your_data.rarer_value(df, outcome)),
        key="positive_" + source_name + outcome,
        help="This becomes the positive class. Recall is the share of these "
             "records the model finds.")

    # -----------------------------------------------------------------
    # Step 3: checks on the data
    # -----------------------------------------------------------------
    st.markdown("#### 3. Checks on the data")
    prepared = your_data.prepare_data(df, outcome, positive)
    for note in prepared["notes"]:
        st.info(note)
    if len(prepared["errors"]) > 0:
        for problem in prepared["errors"]:
            st.error(problem)
        return

    X = prepared["X"]
    y = prepared["y"]
    n_positive = int(y.sum())
    st.success(str(len(X)) + " rows and " + str(X.shape[1]) + " numeric "
               "features are ready. " + str(n_positive) + " positive and "
               + str(len(X) - n_positive) + " negative records.")

    # -----------------------------------------------------------------
    # Step 4: choose the models and run
    # -----------------------------------------------------------------
    st.markdown("#### 4. Choose models")
    chosen = st.multiselect(
        "Models to tune and compare", list(your_data.MODEL_LABELS),
        default=["logreg", "cart"],
        format_func=lambda key: your_data.MODEL_LABELS[key])
    if len(chosen) == 0:
        st.info("Pick at least one model.")
        return
    if "svm" in chosen and len(X) > your_data.MAX_ROWS_SVM:
        st.warning("The support vector machine is limited to "
                   + str(your_data.MAX_ROWS_SVM) + " rows in this hosted "
                   "demo. Remove it or upload a smaller file.")
        return

    run_key = "|".join([source_name, outcome, str(positive),
                        ",".join(sorted(chosen))])
    if st.button("Run the models"):
        with st.spinner("Tuning on the training half. This can take up to "
                        "a minute."):
            output = your_data.run_models(X, y, chosen)
        st.session_state["your_data_run"] = {"key": run_key,
                                             "output": output,
                                             "explanations": {}}

    saved = st.session_state.get("your_data_run")
    if saved is None or saved["key"] != run_key:
        st.info("Press the button to run. Changing the file, outcome or "
                "model choice clears earlier results.")
        return

    # -----------------------------------------------------------------
    # Step 5: results on the held-out test half
    # -----------------------------------------------------------------
    output = saved["output"]
    y_test = output["y_test"]
    X_test = output["X_test"]
    n_test_positive = int(y_test.sum())

    st.markdown("#### 5. Results on the held-out test half")
    floor = your_data.majority_class_accuracy(y_test)
    st.caption(
        "Training half: " + str(len(output["X_train"])) + " rows. Test half: "
        + str(len(y_test)) + " rows, of which " + str(n_test_positive)
        + " are positive. One positive record moves recall by "
        + str(round(100 / n_test_positive, 1)) + " percentage points, so "
        "read the interval, not just the number. Always predicting the "
        "larger class would score " + str(round(100 * floor, 1))
        + " per cent accuracy, which is the floor to beat. Models were tuned "
        "for recall of the positive class.")

    threshold = st.slider(
        "Decision threshold for calling a record positive",
        0.05, 0.95, 0.50, 0.05,
        help="Lowering it catches more positives and raises false alarms.")

    rows = []
    for key in chosen:
        probability = output["models"][key]["test_probability"]
        scores = your_data.score_at_threshold(y_test, probability, threshold)
        free_scores = your_data.threshold_free_scores(y_test, probability)
        low, high = your_data.bootstrap_recall_interval(
            y_test, probability, threshold)
        rows.append({
            "Model": your_data.MODEL_LABELS[key],
            "Recall": round(scores["recall"], 3),
            "Recall 95% interval": "[" + str(round(low, 3)) + ", "
                                   + str(round(high, 3)) + "]",
            "Precision": round(scores["precision"], 3),
            "F1": round(scores["f1"], 3),
            "Accuracy": round(scores["accuracy"], 3),
            "MCC": round(scores["mcc"], 3),
            "ROC-AUC": round(free_scores["roc_auc"], 3),
            "Brier": round(free_scores["brier"], 4),
            "Missed positives": scores["fn"],
            "False alarms": scores["fp"],
            "CV recall (train)": round(
                output["models"][key]["cv_recall"], 3),
        })
    results_table = pd.DataFrame(rows)
    st.dataframe(results_table, width="stretch", hide_index=True)
    st.download_button("Download this table as CSV",
                       results_table.to_csv(index=False),
                       file_name="your_data_results.csv", mime="text/csv")

    best_auc = max(r["ROC-AUC"] for r in rows)
    if best_auc >= 0.995:
        st.info("A ROC-AUC this close to 1.0 deserves a check. Make sure no "
                "column gives the answer away, for example a copy of the "
                "outcome or something recorded after it.")

    # -----------------------------------------------------------------
    # Step 6: look closer at one model
    # -----------------------------------------------------------------
    st.markdown("#### 6. Look closer at one model")
    detail = st.radio("Model", chosen, horizontal=True,
                      format_func=lambda key: your_data.MODEL_LABELS[key])
    model_output = output["models"][detail]
    probability = model_output["test_probability"]
    scores = your_data.score_at_threshold(y_test, probability, threshold)

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix at this threshold**")
        matrix = pd.DataFrame(
            [[scores["tp"], scores["fn"]], [scores["fp"], scores["tn"]]],
            index=["Actually positive", "Actually negative"],
            columns=["Predicted positive", "Predicted negative"])
        st.dataframe(matrix, width="stretch")
        st.markdown("**Settings chosen on the training half**")
        st.json({name.replace("model__", ""): value for name, value
                 in model_output["settings"].items()})

    with right:
        st.markdown("**Which columns the model relied on**")
        cache = saved["explanations"]
        if detail not in cache:
            with st.spinner("Shuffling each column to see what breaks."):
                cache[detail] = your_data.permutation_table(
                    model_output["fitted"], X_test, y_test)
        importance = cache[detail]
        st.bar_chart(importance.head(10).set_index("feature")["auc_drop"])
        st.caption(
            "Drop in test ROC-AUC when that column is shuffled. A larger "
            "drop means more reliance. Columns that measure nearly the same "
            "thing can share credit, so a low value does not prove a column "
            "is useless.")

    if detail == "cart":
        st.markdown("**The tree's own rules**")
        st.code(your_data.tree_rules(model_output["fitted"], X.columns))

    st.caption(PURPOSE_NOTICE)
