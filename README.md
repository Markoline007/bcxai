# Explainable AI for Breast Cancer Classification

A reproducible comparative study of predictive performance, calibrated ensembles and
interpretability on the Wisconsin Diagnostic Breast Cancer (WDBC) benchmark.

**Author:** Markoline Ojok (SEP26/MAIDS/0022U)
**Course:** S26.CAI 7100 Foundations of Artificial Intelligence, Academic Year 2026/2027
**Programme:** MSc Artificial Intelligence and Data Science
**Institution:** School of Computing and Engineering, Universal Technology and
Management University (UTAMU)

**Live prototype:** https://breast-cancer-xai.streamlit.app/
**Repository:** https://github.com/Markoline007/bcxai

---

## Academic boundary

This repository is coursework. The WDBC records were collected at a single United
States institution in the 1990s and are used here only as a reproducible benchmark for
comparing transparent classification workflows. Nothing in this repository has been
validated on patient data from Uganda or anywhere else, and none of it may be used to
diagnose, screen or triage any person. The Streamlit prototype repeats this statement
on every prediction it shows.

---

## How to run the whole thing

Run every command from the repository root (the folder that contains `src/`), not from `src/`.

**Windows PowerShell**

```powershell
cd "D:\Documents\MAIDS\S26.CAI 7100\EOS Project\Exam"      # or wherever you cloned the repository
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-full.txt
```

`requirements-full.txt` carries a second pin for numpy, scipy and SHAP on Python 3.14,
because the lower pins publish no 3.14 Windows wheel and pip would otherwise
try to compile them from source. scikit-learn is pinned to one version throughout, so
the saved models load on either interpreter.

If PowerShell refuses to run the activation script, either use
`.\.venv\Scripts\activate.bat` or allow local scripts once with
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

**macOS and Linux**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-full.txt
```

Then run the pipeline:

```bash

python src/step1_get_data.py          # raw data, checksum, data dictionary
python src/step2_split_and_explore.py # split, screen, outlier policy, VIF audit
python src/step3_train_models.py      # tune 7 estimators on the training half only
python src/step4_evaluate.py          # score once on the held-out test half
python src/step5_explain.py           # glass-box rules, permutation importance, SHAP

```

The prototype is a Streamlit application, so it is started by Streamlit and not by
the Python interpreter. `python src/app.py` will not work.

```bash
streamlit run src/app.py
```

The saved models in `models_or_framework/` were fitted with the versions pinned in
`requirements-full.txt` and `requirements.txt`. If loading them raises a version warning or an error, re-run
steps 1 to 5 to refit everything locally.

The five steps run in order and each one reads only what the step before it wrote, so
the pipeline goes from the raw file to the final tables and figures with no manual
editing in between. `random_state = 42` is set everywhere, so a second run reproduces
the same numbers.

The notebooks in `notebooks/` run the same scripts with `%run` and then explain the
output. They hold no separate copy of the calculations, so the notebooks and the
scripts can never disagree.

### A note on the raw data

`step1_get_data.py` tries to download the original file from
`archive.ics.uci.edu` first. If the network blocks that host, it falls back to the
identical copy bundled inside scikit-learn and records which source it used in
`data_raw/data_manifest.txt`. Re-run the step on a machine that can reach UCI to record
the checksum of the original UCI file.

---

## Folder map

| Folder | What is in it |
| --- | --- |
| `data_raw/` | The unmodified 569-record file, its SHA-256 checksum, the provenance manifest and the 30-feature data dictionary |
| `data_processed/` | The train and test halves, the split screen, the outlier report and written policy, the correlation matrix and the VIF audit |
| `notebooks/` | Three numbered notebooks that run the pipeline and narrate the output |
| `src/` | The five numbered pipeline scripts, the leakage-diagram script and the Streamlit application (`app.py`, with `your_data.py` and `your_data_tab.py` behind its fourth tab) |
| `tests/` | `test_your_data.py`: 35 checks of the upload tab, including that it reproduces Table 4's point estimates for the five single models on the WDBC file |
| `models_or_framework/` | Every fitted pipeline, the chosen settings table and the cached SHAP values for the prototype |
| `results/` | Table 4, Table 5, the saved test predictions, the significance tests, the SHAP consensus and the written analysis plan |
| `figures/` | Fourteen figures at 300 dots per inch |
| `manuscript/` | The journal-style manuscript, the project report and the viva slides |
| `docs/screenshots/` | Screenshots of the four tabs of the prototype |

---

## The Streamlit prototype

One application, four tabs, started with `streamlit run src/app.py`.

| Tab | What it does |
| --- | --- |
| Predict and explain | Pick a held-out record or move the sliders, choose a model and a threshold, and see the probability and why the model said it |
| Model results | Table 4, Table 5 and the SHAP rank agreement |
| About this project | Data provenance and the limits of the work |
| Try your own data | Upload a CSV file with one yes/no outcome column and run the same workflow on it |

The fourth tab applies steps 2 to 4 to any file that fits: automatic checks, one stratified
80/20 split, tuning on the training half only, a single scoring pass on the test half, a
bootstrap interval around recall, and a permutation-importance explanation. The
calculations are in `src/your_data.py` and the page layout is in `src/your_data_tab.py`.

On the WDBC file the tab reproduces the point estimates in Table 4 (recall, precision, F1,
MCC, accuracy, ROC-AUC and Brier score, to rounding) for logistic regression, the decision
tree, K-nearest neighbours, Gaussian naive Bayes and the support vector machine.
`python tests/test_your_data.py` checks that, and checks how the tab handles messy files
(identifier columns, text columns, empty cells, three-class outcomes, files that are too
small or too large). The bootstrap intervals can differ from Table 4 in the third decimal
because the tab resamples the positive records only, while step 4 resamples the whole test
half.

The tab accepts binary outcomes with numeric feature columns, at most 5,000 rows and 100
features (1,500 rows for the support vector machine). It is a teaching demonstration, not a
validated tool, and it asks visitors not to upload patient data.

**Hosting.** The application runs on Streamlit Community Cloud at
https://breast-cancer-xai.streamlit.app/, deployed straight from this repository: entry point
`src/app.py`, Python 3.12, packages from `requirements.txt` (the prototype only;
`requirements-full.txt` adds what steps 1 to 5 and the notebooks need) and the 10 MB upload
limit from `.streamlit/config.toml`. Every push to `main` updates the live app. A free app
sleeps after 12 hours without visitors; anyone who opens it can wake it with one click.

### User guide: using the live app

Open https://breast-cancer-xai.streamlit.app/ in any browser. Nothing needs to be installed.
The red banner at the top of every page is a reminder that this is an academic prototype and
not a clinical tool.

**Predict and explain** (`docs/screenshots/01_predict_and_explain.png`)

1. Under "Choose a record", keep "A real held-out test record" and pick a row. Rows are labelled
   with their recorded diagnosis and whether the ensemble got them right. Row 16 is the one
   malignant record the ensemble missed. Alternatively, choose "Move the sliders myself" to
   build a record from the six most influential measurements.
2. Choose a model and a decision threshold. Lowering the threshold catches more malignant
   records and raises more false alarms.
3. Read the probability, the prediction and the recorded diagnosis. Under "Why the model said
   that", the decision tree shows its exact decision path, logistic regression shows its
   odds ratios, and the ensemble shows the SHAP contributions for test rows.

**Model results** (`docs/screenshots/02_model_results.png`) shows Table 4, Table 5 and how far
the six models agree about feature importance.

**About this project** gives the data provenance and the limits of the study.

**Try your own data** (`docs/screenshots/03_try_your_own_data_upload.png` and
`04_try_your_own_data_results.png`)

1. Upload a CSV file with one yes/no outcome column, or tick "Use the project's own WDBC file
   as an example". Public or invented data only: do not upload patient data.
2. Choose the outcome column and the value you most want to catch.
3. Read the automatic checks: identifier, text and mostly-empty columns are dropped with a note.
4. Choose one or more models and press **Run the models**.
5. Read the results table on the held-out test half, move the threshold slider, and open one
   model to see its confusion matrix, chosen settings and the columns it relied on. The table
   can be downloaded as a CSV file.

With the WDBC example, logistic regression should show recall 0.952 with 2 missed positives,
the same as Table 4.

---

## What was built

Seven estimators, spanning five branches of artificial intelligence, each tuned on
5-fold stratified cross-validation inside the 455 training rows and scored on
malignant recall:

| Tier | Estimator | Branch |
| --- | --- | --- |
| Baseline 1 | DummyClassifier | Non-informative floor |
| Baseline 2 | L2 Logistic Regression | Linear log-odds, glass box |
| Model 1 | Decision Tree (CART) | Symbolic rule induction |
| Model 2 | K-Nearest Neighbours | Instance-based learning |
| Model 3 | Gaussian Naive Bayes | Probabilistic generative |
| Model 4 | Support Vector Machine | Maximum-margin kernel |
| Ensemble | Calibrated Soft-Voting | Isotonic-calibrated LR + CART + SVM |

Every model is fitted twice: once on all 30 features, and once on the 17 that remain
after Variance Inflation Factors are pruned to 10 or below.

---

## Headline results

Scored once on the held-out test half of 114 records, 72 benign and 42 malignant.

| Model | Test recall (95% CI) | Test F1 | ROC-AUC | Brier | Missed malignancies |
| --- | --- | --- | --- | --- | --- |
| DummyClassifier (majority) | 0.000 | 0.000 | 0.500 | 0.3684 | 42 |
| L2 Logistic Regression | 0.952 [0.881, 1.000] | 0.964 | 0.995 | 0.0222 | 2 |
| Decision Tree (CART) | 0.857 [0.738, 0.952] | 0.889 | 0.917 | 0.0732 | 6 |
| K-Nearest Neighbours | 0.857 [0.738, 0.952] | 0.911 | 0.982 | 0.0400 | 6 |
| Gaussian Naive Bayes | 0.833 [0.714, 0.929] | 0.909 | 0.993 | 0.0590 | 7 |
| Support Vector Machine | 0.929 [0.833, 1.000] | 0.963 | 0.993 | 0.0238 | 3 |
| **Calibrated Soft-Voting** | **0.976 [0.929, 1.000]** | **0.988** | **0.998** | **0.0190** | **1** |

Three findings matter more than the ranking itself.

**The ensemble wins on points but not on significance.** It has the highest recall and
the lowest Brier score, and it misses only one of the 42 malignant records. But after
Holm's correction across the six McNemar comparisons, no substantive model differs
significantly from the logistic-regression baseline. On 114 records the apparent
ranking is not statistically separable.

**The glass box is competitive.** L2 logistic regression reaches 0.952 recall, 0.964
F1 and a Brier score of 0.0222 while exposing its full reasoning as standardised odds
ratios. That is the condition under which Rudin (2019) argues an interpretable model
should be preferred.

**Explanations are model-dependent.** Pairwise Spearman agreement between the six
models' SHAP rankings runs from 0.32 to 0.84, averaging 0.60. The SHAP consensus puts
`area_worst`, `perimeter_worst` and `radius_worst` first, while the logistic
regression's own largest standardised weights fall on different features entirely.
Both readings are faithful to their own model: L2 shrinkage spreads weight across
three features that carry nearly the same geometric information. A feature ranking
should therefore be reported together with the model that produced it.

---

## Objective-to-output traceability

| Specific objective | Where the evidence is | Figure | Marking component |
| --- | --- | --- | --- |
| 1. Profile the dataset, audit multicollinearity, partition without leakage | `data_processed/split_check.csv`, `outlier_report.csv`, `outlier_policy.txt`, `vif_report.csv`, `vif_pruning_log.csv` | `fig_class_balance`, `fig_feature_distributions`, `fig_correlation_heatmap` | B, C |
| 2. Implement and tune two baselines, four classifiers and a calibrated ensemble | `models_or_framework/chosen_settings.csv` and 14 saved `.joblib` pipelines | — | D, E |
| 3. Evaluate on withheld test data with intervals, threshold sweeps and paired tests | `results/table4_primary_results.csv`, `table5_error_robustness.csv`, `mcnemar_tests.csv`, `test_predictions.csv`, `analysis_plan_note.txt` | `fig_roc_curves`, `fig_calibration_curves`, `fig_confusion_matrix` | F |
| 4. Compare intrinsic explanations against permutation importance and SHAP consensus | `results/cart_decision_rules.txt`, `logreg_odds_ratios.csv`, `permutation_importance.csv`, `shap_mean_abs.csv`, `shap_consensus_ranks.csv`, `shap_rank_agreement.csv` | `fig_cart_tree`, `fig_shap_beeswarm_logreg`, `fig_shap_consensus`, `fig_shap_rank_agreement`, three waterfall plots | F |
| 5. Build and verify the Streamlit prototype with a permanent non-clinical disclaimer | `src/app.py`, `src/your_data.py`, `src/your_data_tab.py`, `tests/test_your_data.py`, `models_or_framework/shap_cache_ensemble.joblib` | `docs/screenshots/` | G |

---

## How leakage is prevented

- The test half is created in step 2 and written to disk. It is read again only in
  step 4, after every setting has been frozen.
- `StandardScaler` sits inside a scikit-learn `Pipeline` for logistic regression,
  K-Nearest Neighbours, the SVM and the ensemble. Feature means and standard
  deviations are therefore fitted on the four training folds of each split, never on
  the fold being scored.
- Correlations and Variance Inflation Factors are computed on the training half alone.
  The pruned feature list is derived from training data only.
- Calibration uses `CalibratedClassifierCV` with the same 5-fold layout, and the
  choice between Platt scaling and isotonic regression is made on out-of-fold
  probabilities obtained with `cross_val_predict`.
- The decision threshold, the bootstrap seed and the analysis plan were all fixed
  before the test half was opened. The plan is recorded in
  `results/analysis_plan_note.txt`.

---

## Known limits

- The 569 records come from one institution and one decade. Internal validation here
  is methodological and is never presented as clinical validation.
- The test half holds 42 malignant records, so a single case moves recall by about 2.4
  percentage points. This is why every headline metric carries a bootstrap interval
  and why the significance tests matter more than the ranking.
- KernelSHAP is approximate. It is used with a 10-centroid background summary and 100
  sampled coalitions per record, which trades precision for a run time that fits a
  coursework project.
- SHAP values and permutation importances describe what a model relied on. They do not
  establish a biological cause.

---

## Licence and attribution

The WDBC dataset is distributed by the UCI Machine Learning Repository under CC BY 4.0
(DOI 10.24432/C5DW2B), created by W. H. Wolberg, W. N. Street and O. L. Mangasarian.
This coursework repository is submitted for academic assessment at UTAMU.
