
from pathlib import Path
import json
import gc

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
SPLIT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_FILE = (
    ROOT
    / "data"
    / "models"
    / "class_weight_experiments"
    / "hist_gradient_uniform.joblib"
)

OUTPUT_DIR = ROOT / "reports" / "uniform_candidate_test"

CHUNK_SIZE = 50000
TEST_SPLIT = 2


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SENTINELX - UNIFORM MODEL TEST EVALUATION")
    print("=" * 65)

    print("\nLoading model...")
    model = joblib.load(MODEL_FILE)

    print("Model:", type(model).__name__)
    print("Model features:", model.n_features_in_)

    assignments = np.load(SPLIT_FILE)

    y_true_parts = []
    X_test_parts = []

    row_offset = 0

    print("\nReading test records from dataset...")

    for chunk in pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE):
        chunk_length = len(chunk)

        chunk_assignments = assignments[
            row_offset:row_offset + chunk_length
        ]

        if len(chunk_assignments) != chunk_length:
            raise ValueError("Split assignment length mismatch.")

        mask = chunk_assignments == TEST_SPLIT

        if mask.any():
            test_chunk = chunk.loc[mask].copy()

            y = test_chunk["Label"].astype(str)

            X = test_chunk.drop(
                columns=["Label", "source_file"],
                errors="ignore",
            )

            X = X.apply(pd.to_numeric, errors="coerce")
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.astype(np.float32)

            if X.shape[1] != model.n_features_in_:
                raise ValueError(
                    f"Feature mismatch: dataset has {X.shape[1]}, "
                    f"model expects {model.n_features_in_}"
                )

            X_test_parts.append(X)
            y_true_parts.append(y)

        row_offset += chunk_length

        print(f"Processed {row_offset:,} dataset rows...")

    if row_offset != len(assignments):
        raise ValueError(
            f"Dataset rows ({row_offset}) do not match "
            f"split assignments ({len(assignments)})."
        )

    print("\nCombining test data...")

    X_test = pd.concat(X_test_parts, ignore_index=True)
    y_true = pd.concat(y_true_parts, ignore_index=True)

    print("Test records:", len(y_true))
    print("Feature count:", X_test.shape[1])
    print("Actual classes:", y_true.nunique())

    print("\nGenerating predictions...")

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    macro_recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    weighted_f1 = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics = pd.DataFrame([{
        "model": "HistGradientBoosting - Uniform",
        "test_records": len(y_true),
        "number_of_classes": y_true.nunique(),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }])

    metrics.to_csv(
        OUTPUT_DIR / "final_metrics.csv",
        index=False,
    )

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    labels = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    pd.DataFrame(
        cm,
        index=labels,
        columns=labels,
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    metadata = {
        "model": "HistGradientBoosting - Uniform",
        "model_file": str(MODEL_FILE),
        "test_split_id": TEST_SPLIT,
        "test_records": len(y_true),
        "feature_count": X_test.shape[1],
        "test_split_used_for_training": False,
        "test_split_used_for_tuning": False,
        "note": (
            "This model was evaluated on the existing group-aware "
            "test split. The test split has also been used previously "
            "to evaluate another candidate model."
        ),
    }

    with open(
        OUTPUT_DIR / "evaluation_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("UNIFORM MODEL TEST RESULTS")
    print("=" * 65)
    print(metrics.to_string(index=False))
    print("\nEvaluation files saved to:", OUTPUT_DIR)

    del X_test, y_true, y_pred
    gc.collect()


if __name__ == "__main__":
    main()
