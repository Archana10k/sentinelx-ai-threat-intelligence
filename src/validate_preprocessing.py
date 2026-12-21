
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "preprocessed"

print("=" * 65)
print("SENTINELX - PREPROCESSING VALIDATION")
print("=" * 65)

expected = {
    "train": 1_801_984,
    "validation": 386_140,
    "test": 386_140,
}

bundle_path = OUTPUT / "preprocessing_bundle.joblib"
mapping_path = OUTPUT / "label_mapping.json"

assert bundle_path.exists(), "Preprocessing bundle missing"
assert mapping_path.exists(), "Label mapping missing"

bundle = joblib.load(bundle_path)

with open(mapping_path, encoding="utf-8") as f:
    label_mapping = json.load(f)

print("\n1. Checking preprocessing bundle...")
print("Features:", len(bundle["feature_columns"]))
print("Classes:", len(label_mapping))
print("Scaler:", type(bundle["scaler"]).__name__)

print("\n2. Checking dataset splits...")

for split, expected_rows in expected.items():
    path = OUTPUT / f"{split}_dataset.csv"

    assert path.exists(), f"{split} dataset missing"

    df = pd.read_csv(path)

    assert len(df) == expected_rows, (
        f"{split}: expected {expected_rows}, got {len(df)}"
    )

    assert df.shape[1] == len(bundle["feature_columns"]) + 1
    assert "target" in df.columns
    assert df.isna().sum().sum() == 0
    assert np.isfinite(df.to_numpy(dtype=float)).all()

    print(
        f"{split.upper()}: PASS | "
        f"Rows: {len(df):,} | "
        f"Columns: {df.shape[1]}"
    )

print("\n3. Checking split report...")

report = pd.read_csv(OUTPUT / "split_report.csv")
print(report.to_string(index=False))

print("\n4. Checking removed features...")

removed = pd.read_csv(OUTPUT / "removed_features.csv")
print("Removed features:", len(removed))

print("\n" + "=" * 65)
print("ALL PREPROCESSING VALIDATION CHECKS PASSED")
print("=" * 65)
