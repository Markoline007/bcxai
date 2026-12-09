"""
Step 1: Get the raw WDBC data and record where it came from.

What this script does, in order:
  1. Try to download the raw file from the UCI Machine Learning Repository.
  2. If that download is blocked, fall back to the copy that ships inside
     scikit-learn. It holds the same 569 records.
  3. Save the raw table to data_raw/wdbc_raw.csv without changing any value.
  4. Work out the SHA-256 checksum of that file and write a provenance manifest.
  5. Write the 30-feature data dictionary.

Run it with:  python src/step1_get_data.py
"""

import hashlib
import os
import urllib.request

import pandas as pd

# ---------------------------------------------------------------------
# Folder paths. Everything is relative to the repository root so that the
# script runs the same way on any machine.
# ---------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_FOLDER = os.path.join(ROOT, "data_raw")

UCI_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "breast-cancer-wisconsin/wdbc.data")

# The ten base measurements. Each one appears three times in the file:
# as a mean, as a standard error (_se), and as the worst (largest) value.
BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry",
    "fractal_dimension",
]

# Units and a plain-language definition for each base measurement.
# Source: Street, Wolberg and Mangasarian (1993).
FEATURE_NOTES = {
    "radius": ("pixels", "Mean distance from the centre of the nucleus to points on its edge"),
    "texture": ("grey-level SD", "Standard deviation of the grey-scale pixel values"),
    "perimeter": ("pixels", "Total length of the boundary around the nucleus"),
    "area": ("square pixels", "Area enclosed by the nuclear boundary"),
    "smoothness": ("ratio", "Local variation in the radius lengths along the boundary"),
    "compactness": ("ratio", "Shape factor computed as (perimeter squared / area) minus 1.0"),
    "concavity": ("ratio", "Severity of the concave dents in the boundary"),
    "concave_points": ("count", "Number of concave sections of the boundary"),
    "symmetry": ("ratio", "Symmetry of the nucleus about its longest axis"),
    "fractal_dimension": ("index", "Boundary roughness, measured as coastline approximation minus 1"),
}


def build_column_names():
    """Return the 32 column names in the order the raw UCI file uses."""
    names = ["id", "diagnosis"]
    for suffix in ["mean", "se", "worst"]:
        for base in BASE_FEATURES:
            names.append(base + "_" + suffix)
    return names


def load_from_uci():
    """Download the raw file from UCI. Returns a DataFrame, or None on failure."""
    print("Trying to download the raw file from UCI ...")
    local_copy = os.path.join(RAW_FOLDER, "wdbc.data")
    urllib.request.urlretrieve(UCI_URL, local_copy)
    table = pd.read_csv(local_copy, header=None, names=build_column_names())
    print("Downloaded from UCI.")
    return table


def load_from_sklearn():
    """Fall back to the copy of the same data that ships inside scikit-learn."""
    print("UCI was not reachable. Using the copy inside scikit-learn instead.")
    from sklearn.datasets import load_breast_cancer

    bundle = load_breast_cancer(as_frame=True)
    table = bundle.frame.copy()

    # scikit-learn renames the columns and flips the label, so put both
    # back into the original UCI form before anything else happens.
    # scikit-learn writes "mean radius", "radius error" and "worst radius".
    # The UCI order and naming is radius_mean, radius_se, radius_worst.
    rename_map = {}
    for base in BASE_FEATURES:
        spaced = base.replace("_", " ")
        rename_map["mean " + spaced] = base + "_mean"
        rename_map[spaced + " error"] = base + "_se"
        rename_map["worst " + spaced] = base + "_worst"
    table = table.rename(columns=rename_map)

    # In scikit-learn, target 0 means malignant and 1 means benign.
    # The raw UCI file uses the letters M and B, so convert back to letters.
    table["diagnosis"] = table["target"].map({0: "M", 1: "B"})
    table = table.drop(columns=["target"])

    # The scikit-learn copy has no patient ID column. Add a row number so the
    # column layout matches the UCI file exactly.
    table.insert(0, "id", range(1, len(table) + 1))
    table = table[build_column_names()]
    return table


def sha256_of_file(path):
    """Return the SHA-256 checksum of a file, read in small blocks."""
    hasher = hashlib.sha256()
    opened_file = open(path, "rb")
    while True:
        block = opened_file.read(65536)
        if not block:
            break
        hasher.update(block)
    opened_file.close()
    return hasher.hexdigest()


def write_manifest(raw_path, source_label, table):
    """Write the provenance record described in Table 2 of the proposal."""
    checksum = sha256_of_file(raw_path)
    benign_count = int((table["diagnosis"] == "B").sum())
    malignant_count = int((table["diagnosis"] == "M").sum())
    total = len(table)

    lines = []
    lines.append("RAW DATA MANIFEST AND PROVENANCE RECORD")
    lines.append("Project: S26.CAI 7100 end-of-semester project, UTAMU")
    lines.append("")
    lines.append("Dataset title    : Breast Cancer Wisconsin (Diagnostic)")
    lines.append("UCI dataset ID   : 17")
    lines.append("DOI              : 10.24432/C5DW2B")
    lines.append("UCI page         : https://archive.ics.uci.edu/dataset/17/"
                 "breast+cancer+wisconsin+diagnostic")
    lines.append("Creators         : W. H. Wolberg, W. N. Street, O. L. Mangasarian")
    lines.append("Donated to UCI   : November 1995")
    lines.append("Licence          : CC BY 4.0")
    lines.append("")
    lines.append("Source used in this run : " + source_label)
    lines.append("Saved raw file          : data_raw/wdbc_raw.csv")
    lines.append("SHA-256 of saved file   : " + checksum)
    lines.append("")
    lines.append("Rows                : " + str(total))
    lines.append("Columns             : " + str(table.shape[1])
                 + " (1 id, 1 diagnosis, 30 numeric features)")
    lines.append("Missing values      : " + str(int(table.isna().sum().sum())))
    lines.append("Benign (B)          : " + str(benign_count)
                 + " (" + str(round(100.0 * benign_count / total, 2)) + "%)")
    lines.append("Malignant (M)       : " + str(malignant_count)
                 + " (" + str(round(100.0 * malignant_count / total, 2)) + "%)")
    lines.append("")
    lines.append("Privacy: the file is a fully de-identified public benchmark. It holds no")
    lines.append("patient names, dates or any other protected health information.")
    lines.append("")
    lines.append("Note: if this run used the scikit-learn copy, re-run the script on a")
    lines.append("machine that can reach archive.ics.uci.edu to record the checksum of")
    lines.append("the original UCI file.")

    manifest_path = os.path.join(RAW_FOLDER, "data_manifest.txt")
    manifest_file = open(manifest_path, "w")
    manifest_file.write("\n".join(lines) + "\n")
    manifest_file.close()
    print("Wrote data_raw/data_manifest.txt")
    print("SHA-256:", checksum)


def write_data_dictionary():
    """Write one row per feature: name, summary type, units and definition."""
    rows = []
    suffix_labels = {
        "mean": "Mean of the measurement across the nuclei in the image",
        "se": "Standard error of the measurement across the nuclei",
        "worst": "Mean of the three largest values in the image",
    }
    for suffix in ["mean", "se", "worst"]:
        for base in BASE_FEATURES:
            units, definition = FEATURE_NOTES[base]
            rows.append({
                "feature_name": base + "_" + suffix,
                "base_measurement": base,
                "summary_type": suffix,
                "summary_meaning": suffix_labels[suffix],
                "units": units,
                "definition": definition,
            })
    dictionary = pd.DataFrame(rows)
    out_path = os.path.join(RAW_FOLDER, "data_dictionary.csv")
    dictionary.to_csv(out_path, index=False)
    print("Wrote data_raw/data_dictionary.csv with", len(dictionary), "features")


# ---------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------
if not os.path.isdir(RAW_FOLDER):
    os.makedirs(RAW_FOLDER)

# Step 1 and 2: try UCI first, fall back to scikit-learn.
try:
    raw_table = load_from_uci()
    source_used = "UCI Machine Learning Repository (" + UCI_URL + ")"
except Exception as problem:
    print("UCI download failed:", problem)
    raw_table = load_from_sklearn()
    source_used = ("scikit-learn bundled copy of the same dataset "
                   "(sklearn.datasets.load_breast_cancer)")

# Step 3: save the raw table unchanged.
raw_csv_path = os.path.join(RAW_FOLDER, "wdbc_raw.csv")
raw_table.to_csv(raw_csv_path, index=False)
print("Wrote data_raw/wdbc_raw.csv with shape", raw_table.shape)

# Step 4: provenance manifest with the checksum.
write_manifest(raw_csv_path, source_used, raw_table)

# Step 5: data dictionary.
write_data_dictionary()

print("Step 1 finished.")
