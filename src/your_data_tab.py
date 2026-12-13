"""
Page layout for the "Try any dataset" tab.

Every calculation lives in your_data.py. This file only decides what appears
on the page and in which order, so the steps on screen match the steps of the
project: data, outcome, feature columns, checks, models, results, and the
explanations (whole model, then one record).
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


EXAMPLE_LABEL = "The project's breast cancer data (WDBC example)"
UPLOAD_LABEL = "Upload my own CSV file"


def show(example_path):
    st.subheader("Run the same workflow on any dataset")
    st.markdown(
        "Use the project's breast cancer data, or upload a CSV file that has "
        "**one yes/no outcome column**. Choose the outcome and the columns "
        "the models may use. The app checks the data, splits it once into "
        "training and test halves, tunes the models you pick on the "
        "training half only, scores the test half once, and explains what "
        "each model relied on, overall and for one record."
    )
    st.warning(PRIVACY_NOTICE)

    # -----------------------------------------------------------------
    # Step 1: the data
    # -----------------------------------------------------------------
    st.markdown("#### 1. Choose the data")
    source = st.radio("Data", [EXAMPLE_LABEL, UPLOAD_LABEL], index=0,
                      horizontal=True)

    df = None
    source_name = ""
    if source == UPLOAD_LABEL:
        uploaded = st.file_uploader("CSV file, up to 10 MB", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV file to begin, or switch back to the "
                    "example.")
            return
        try:
            df = read_csv_file(uploaded.getvalue())
            source_name = uploaded.name
        except Exception as problem:
            st.error("This file could not be read as a CSV: " + str(problem))
            return
    else:
        df = pd.read_csv(example_path)
        source_name = "wdbc_raw.csv (project example)"

    if df.shape[1] < 2:
        st.error("The file needs at least two columns: an outcome and one "
                 "feature. If it has more, check that the columns are "
                 "separated by commas or semicolons.")
        return

    st.caption(source_name + ": " + str(df.shape[0]) + " rows and "
               + str(df.shape[1]) + " columns. First five rows:")
    st.dataframe(df.head(5), width="stretch")

    # -----------------------------------------------------------------
    # Step 2: which column is the outcome, and which value is the one to catch
    # -----------------------------------------------------------------
    st.markdown("#### 2. Choose the outcome")
    columns = list(df.columns)
    guess = your_data.guess_outcome(df)
    outcome = st.selectbox(
        "Outcome column (the yes/no answer the models learn to predict)",
        columns, index=columns.index(guess), key="outcome_" + source_name)
    problem = your_data.outcome_problem(df, outcome)
    if problem is not None:
        st.error(problem)
        candidates = your_data.find_outcome_candidates(df)
        if candidates:
            st.info("Columns in this file that hold exactly two values: "
                    + ", ".join(str(c) for c in candidates) + ".")
        return

    values = your_data.distinct_values(df, outcome)
    positive = st.selectbox(
        "Which value is the one you most want to catch?", values,
        index=values.index(your_data.rarer_value(df, outcome)),
        key="positive_" + source_name + str(outcome),
        help="This becomes the positive class. Recall is the share of these "
             "records the model finds.")

    # -----------------------------------------------------------------
    # Step 3: which columns the models may use
    # -----------------------------------------------------------------
    st.markdown("#### 3. Choose the feature columns")
    options = [name for name in columns if name != outcome]
    features = st.multiselect(
        "Columns the models may use", options,
        default=your_data.default_feature_columns(df, outcome),
        key="features_" + source_name + str(outcome),
        help="Leave out anything recorded after the outcome was known, or "
             "anything that simply restates it. It would make the scores "
             "look better than they really are.")
    st.caption(
        "Numeric columns are used as numbers. Text columns with at most "
        + str(your_data.MAX_CATEGORIES) + " different values are treated as "
        "categories and one-hot encoded. Identifier columns such as 'id' "
        "are left out by default.")

    # -----------------------------------------------------------------
    # Step 4: checks on the data
    # -----------------------------------------------------------------
    st.markdown("#### 4. Checks on the data")
    prepared = your_data.prepare_data(df, outcome, positive, features)
    for note in prepared["notes"]:
        st.info(note)
    if len(prepared["errors"]) > 0:
        for problem in prepared["errors"]:
            st.error(problem)
        return

    X = prepared["X"]
    y = prepared["y"]
    numeric_columns = prepared["numeric_columns"]
    categorical_columns = prepared["categorical_columns"]
    n_positive = int(y.sum())
    st.success(str(len(X)) + " rows are ready, with "
               + str(len(numeric_columns)) + " numeric and "
               + str(len(categorical_columns)) + " category feature(s). "
               + str(n_positive) + " positive and "
               + str(len(X) - n_positive) + " negative records.")

    # -----------------------------------------------------------------
    # Step 5: choose the models and run
    # -----------------------------------------------------------------
    st.markdown("#### 5. Choose models")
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

    run_key = "|".join([source_name, str(outcome), str(positive),
                        ",".join(str(c) for c in X.columns),
                        ",".join(sorted(chosen))])
    if st.button("Run the models"):
        with st.spinner("Tuning on the training half. This can take up to "
                        "a minute."):
            output = your_data.run_models(X, y, chosen, numeric_columns,
                                          categorical_columns)
        st.session_state["your_data_run"] = {"key": run_key,
                                             "output": output,
                                             "explanations": {}}

    saved = st.session_state.get("your_data_run")
    if saved is None or saved["key"] != run_key:
        st.info("Press the button to run. Changing the data, outcome, "
                "feature columns or model choice clears earlier results.")
        return

    # -----------------------------------------------------------------
    # Step 6: results on the held-out test half
    # -----------------------------------------------------------------
    output = saved["output"]
    y_test = output["y_test"]
    X_test = output["X_test"]
    n_test_positive = int(y_test.sum())

    st.markdown("#### 6. Results on the held-out test half")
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

    for key in chosen:
        warning = output["models"][key].get("warning")
        if warning:
            st.warning(warning)

    best_auc = max(r["ROC-AUC"] for r in rows)
    if best_auc >= 0.995:
        st.info("A ROC-AUC this close to 1.0 deserves a check. Make sure no "
                "column gives the answer away, for example a copy of the "
                "outcome or something recorded after it.")

    # -----------------------------------------------------------------
    # Step 7: look closer at one model
    # -----------------------------------------------------------------
    st.markdown("#### 7. Look closer at one model")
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
        st.code(your_data.tree_rules(model_output["fitted"]))
        if categorical_columns:
            st.caption("A one-hot column such as 'sex = F' is 1 when the "
                       "record has that value, so '<= 0.50' means 'not F'.")
    if detail == "logreg":
        st.markdown("**The logistic regression's own weights**")
        weights = your_data.logistic_weights(model_output["fitted"])
        st.dataframe(weights.head(15).round(3), width="stretch",
                     hide_index=True)
        st.caption(
            "Numbers were standardised, so a weight is the change in "
            "log-odds of the positive class for one standard deviation more "
            "of that column. For a category it is the change for having that "
            "value. An odds ratio above 1 pushes towards positive.")

    # -----------------------------------------------------------------
    # Step 8: explain one record
    # -----------------------------------------------------------------
    st.markdown("#### 8. Why the model called one test record what it did")
    test_rows = list(range(len(X_test)))
    position = st.selectbox(
        "Test record", test_rows,
        format_func=lambda i: "Record " + str(i + 1) + " of "
        + str(len(X_test)) + " (actually "
        + ("positive" if int(y_test.iloc[i]) == 1 else "negative") + ")",
        key="record_" + run_key + detail)
    record = X_test.iloc[[position]]
    base, local = your_data.explain_one_record(
        model_output["fitted"], output["X_train"], record)
    verdict = "positive" if base >= threshold else "negative"
    st.markdown(
        "**" + your_data.MODEL_LABELS[detail] + "** gives this record a "
        "probability of **" + str(round(base, 3)) + "** of being positive, "
        "so at a threshold of " + str(threshold) + " it is called **"
        + verdict + "**. It is actually "
        + ("positive" if int(y_test.iloc[position]) == 1 else "negative")
        + ".")
    st.bar_chart(local.head(10).set_index("feature")["effect"])
    shown = local.head(10).copy()
    shown["value"] = shown["value"].astype(str)
    shown["effect"] = shown["effect"].round(3)
    st.dataframe(shown, width="stretch", hide_index=True)
    st.caption(
        "Effect = this record's probability minus the average probability "
        "when that one column is given values from 50 training records "
        "instead. Above zero, the record's value pushed it towards "
        "positive; below zero, away. Columns that carry the same "
        "information can share credit, so read this with the table above.")

    st.caption(PURPOSE_NOTICE)
