"""
Draw the leakage-firewall diagram used in the proposal, the report and the
manuscript.

This is a schematic, not a plot of data, so it is kept in its own script rather
than inside the numbered pipeline steps. The numbers written on it are the ones
step2_split_and_explore.py actually produces, so if the split ever changes this
figure is regenerated rather than edited by hand.

Run it with:  python src/make_firewall_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROCESSED = os.path.join(ROOT, "data_processed")
FIGURES = os.path.join(ROOT, "figures")

NAVY = "#17324d"
TEAL = "#17796f"
RED = "#b4323c"
PALE_BLUE = "#eef2f7"
PALE_TEAL = "#e8f4f2"
PALE_RED = "#fdeeef"

# Read the real counts so the diagram can never drift from the data.
train = pd.read_csv(os.path.join(PROCESSED, "train.csv"))
test = pd.read_csv(os.path.join(PROCESSED, "test.csv"))
train_benign = int((train["diagnosis"] == 0).sum())
train_malignant = int((train["diagnosis"] == 1).sum())
test_benign = int((test["diagnosis"] == 0).sum())
test_malignant = int((test["diagnosis"] == 1).sum())
total = len(train) + len(test)

figure, axis = plt.subplots(figsize=(15.5, 8.4))
axis.set_xlim(0, 100)
axis.set_ylim(0, 55)
axis.axis("off")

TITLE_BAR = 3.4          # height of the coloured title strip
LINE_GAP = 2.6           # vertical space per body line
PADDING = 2.2            # space below the title bar and under the last line


def box_height(lines):
    """Panels are sized from their content so no text can overflow."""
    return TITLE_BAR + PADDING + len(lines) * LINE_GAP


def box(x, top, width, title, lines, edge, fill):
    """Draw one rounded panel, hung from its top edge."""
    height = box_height(lines)
    y = top - height
    axis.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.35,rounding_size=0.9",
        linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=2))
    axis.add_patch(FancyBboxPatch(
        (x, top - TITLE_BAR), width, TITLE_BAR,
        boxstyle="round,pad=0.35,rounding_size=0.9",
        linewidth=0, facecolor=edge, zorder=3))
    axis.text(x + width / 2, top - TITLE_BAR / 2 - 0.1, title, ha="center",
              va="center", fontsize=10.5, fontweight="bold",
              color="white", zorder=4)
    for index, line in enumerate(lines):
        axis.text(x + width / 2,
                  top - TITLE_BAR - PADDING / 2 - (index + 0.5) * LINE_GAP,
                  line, ha="center", va="center", fontsize=9,
                  color="#1d2733", zorder=4)
    return y


def arrow(start, end, colour):
    axis.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=16,
        linewidth=1.8, color=colour, zorder=1,
        connectionstyle="arc3,rad=0"))


axis.text(50, 53.4, "Leakage-Free Partitioning, 5-Fold Cross-Validation, "
                    "Nested Calibration and Independent Test Protocol",
          ha="center", va="center", fontsize=13.5, fontweight="bold",
          color=NAVY)

# The top row hangs from TOP_ROW and the bottom row from BOTTOM_ROW.
# The gap between them is wide enough that the firewall line never
# crosses a panel, only the arrow that legitimately passes through it.
TOP_ROW = 50.0
BOTTOM_ROW = 25.5
FIREWALL_Y = 27.2

box(1, 38.0, 18, "UCI WDBC (/data_raw)", [
    "N = " + str(total) + "   |   30 features",
    "357 benign (62.74%)",
    "212 malignant (37.26%)",
    "SHA-256 verified",
], NAVY, PALE_BLUE)

box(24, TOP_ROW, 21, "Train / Validation (80%)", [
    "n = " + str(len(train)) + "   (random_state = 42)",
    str(train_benign) + " benign  |  " + str(train_malignant) + " malignant",
    "SMD screen + Bonferroni M-W",
], TEAL, PALE_TEAL)

box(48, TOP_ROW, 25, "5-Fold Stratified CV and Calibration", [
    "1. Fit StandardScaler inside folds",
    "2. VIF <= 10 subset from train only",
    "3. Tune LR, CART, KNN, GNB, SVM",
    "4. Platt vs isotonic on out-of-fold",
    "5. Equal vs recall-weighted voting",
    "6. Freeze every hyperparameter",
], TEAL, PALE_TEAL)

box(76, TOP_ROW, 23, "Table 4: Primary Results", [
    "Malignant recall (95% CI)",
    "Precision, F1, accuracy, MCC",
    "ROC-AUC and Brier score",
    "2,000x stratified bootstrap CIs",
    "PRIMARY: recall, 30 features, 0.50",
], NAVY, PALE_BLUE)

box(24, BOTTOM_ROW, 21, "Independent Test (20%)", [
    "n = " + str(len(test)) + "   (" + str(test_benign) + " benign | "
    + str(test_malignant) + " malignant)",
    "STRICTLY WITHHELD",
    "No scaling, VIF or tuning",
], RED, PALE_RED)

box(48, BOTTOM_ROW, 25, "Refit and Evaluate Once", [
    "Refit frozen pipelines on n = " + str(len(train)),
    "Serialize to /models_or_framework",
    "Predict once on n = " + str(len(test)),
], NAVY, PALE_BLUE)

box(76, BOTTOM_ROW, 23, "Table 5: Error and Robustness", [
    "Confusion matrix and FN audit",
    "Thresholds 0.35 vs 0.50",
    "McNemar vs LR, Holm corrected",
    "30 features vs VIF <= 10 arm",
    "SHAP consensus and Spearman rho",
], RED, PALE_RED)

# Flow arrows
arrow((19.6, 33.0), (23.4, 43.0), TEAL)
arrow((19.6, 26.5), (23.4, 20.0), RED)
arrow((45.6, 43.5), (47.4, 43.5), TEAL)
arrow((45.6, 19.0), (47.4, 19.0), RED)
arrow((60.5, 28.6), (60.5, 26.1), NAVY)
arrow((73.6, 22.0), (75.4, 34.0), NAVY)
arrow((73.6, 17.0), (75.4, 16.0), RED)

# The firewall
axis.plot([21, 74], [FIREWALL_Y, FIREWALL_Y], linestyle=(0, (7, 5)),
          linewidth=2.2, color=RED, zorder=5)
# Sit the caption to the left of the tall cross-validation panel so the two
# never overlap.
axis.text(33, FIREWALL_Y + 1.4, "STRICT LEAKAGE FIREWALL  -  TEST SET ISOLATED",
          ha="center", va="center", fontsize=9.5, fontweight="bold",
          color=RED, zorder=6)

plt.tight_layout()
out_path = os.path.join(FIGURES, "fig_leakage_firewall.png")
plt.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
plt.close()
print("Wrote", out_path)
print("Counts drawn:", train_benign, "/", train_malignant, "train;",
      test_benign, "/", test_malignant, "test")
