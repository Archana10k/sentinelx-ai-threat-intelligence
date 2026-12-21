from pathlib import Path
import gc
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_FILE = (
    ROOT / "data" / "models" / "resampling_experiments"
    / "hyperparameter_tuning" / "higher_capacity.joblib"
)

REPORT_DIR = ROOT / "reports" / "final_evaluation"

CHUNK_SIZE = 50_000
TEST_SPLIT = 2
RARE_CLASS_THRESHOLD = 1_000
BENIGN_LABEL = "BENIGN"


def main():
    print("=" * 70)
    print("SENTINELX - FINAL MODEL TEST EVALUATION")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # 1. Verify and load model
    # -------------------------------------------------
    print("\n[1/6] Loading final model...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    model = joblib.load(MODEL_FILE)
    classes = np.asarray(model.classes_).astype(str)

    if BENIGN_LABEL not in classes:
        raise ValueError("BENIGN class is missing from the model.")

    print("Model:", type(model).__name__)
    print("Expected features:", model.n_features_in_)
    print("Number of classes:", len(classes))

    # -------------------------------------------------
    # 2. Load split assignments
    # -------------------------------------------------
    print("\n[2/6] Loading group-aware split assignments...")

    assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

    print("Total assignments:", len(assignments))
    print("Test split:", TEST_SPLIT)

    # -------------------------------------------------
    # 3. Read only the test split
    # -------------------------------------------------
    print("\n[3/6] Evaluating untouched test records...")

    y_true_parts = []
    y_pred_parts = []

    feature_columns = None
    row_offset = 0
    total_test_records = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE),
        start=1
    ):
        chunk.columns = chunk.columns.str.strip()

        end_offset = row_offset + len(chunk)
        split_values = assignments[row_offset:end_offset]

        if len(split_values) != len(chunk):
            raise ValueError("Split assignment length mismatch.")

        # Select only test records.
        test_rows = chunk.loc[split_values == TEST_SPLIT].copy()

        row_offset = end_offset

        if test_rows.empty:
            continue

        if feature_columns is None:
            feature_columns = [
                col for col in chunk.columns
                if col.lower() not in ("label", "source_file")
            ]

            if len(feature_columns) != model.n_features_in_:
                raise ValueError(
                    f"Feature mismatch: dataset has "
                    f"{len(feature_columns)}, model expects "
                    f"{model.n_features_in_}."
                )

        if "Label" not in test_rows.columns:
            raise ValueError("Label column is missing.")

        # Reproduce training-time feature preparation.
        X = test_rows[feature_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.to_numpy(dtype=np.float32)

        y_true = (
            test_rows["Label"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .to_numpy()
        )

        # Predict without fitting or modifying the model.
        predictions = model.predict(X)

        y_true_parts.extend(y_true.tolist())
        y_pred_parts.extend(predictions.tolist())

        total_test_records += len(test_rows)

        print(
            f"Test records evaluated: {total_test_records:,}",
            end="\r"
        )

        del chunk, test_rows, X, predictions, y_true
        gc.collect()

    print()

    if row_offset != len(assignments):
        raise ValueError(
            "Master dataset and split assignment lengths differ."
        )

    if total_test_records == 0:
        raise ValueError("No test records were evaluated.")

    if total_test_records != int(np.sum(assignments == TEST_SPLIT)):
        raise ValueError("Test record count does not match split assignments.")

    y_true = np.asarray(y_true_parts)
    y_pred = np.asarray(y_pred_parts).astype(str)

    # Prevent silently excluding unexpected target labels.
    unknown_labels = sorted(set(y_true) - set(classes))

    if unknown_labels:
        raise ValueError(
            f"Test dataset contains labels not known to the model: "
            f"{unknown_labels}"
        )

    print("Total test records:", f"{total_test_records:,}")

    # -------------------------------------------------
    # 4. Calculate evaluation metrics
    # -------------------------------------------------
    print("\n[4/6] Calculating final metrics...")

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    )

    macro_recall = recall_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    )

    weighted_f1 = f1_score(
        y_true, y_pred, labels=classes,
        average="weighted", zero_division=0
    )

    metrics = pd.DataFrame([{
        "model": "HistGradientBoosting - Higher Capacity",
        "test_records": total_test_records,
        "number_of_classes": len(classes),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }])

    metrics.to_csv(REPORT_DIR / "final_metrics.csv", index=False)

    # -------------------------------------------------
    # 5. Classification and security reports
    # -------------------------------------------------
    print("\n[5/6] Generating classification reports...")

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).T
    report_df.to_csv(REPORT_DIR / "classification_report.csv")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes
    )

    cm_df = pd.DataFrame(
        cm,
        index=classes,
        columns=classes
    )

    cm_df.index.name = "Actual"
    cm_df.columns.name = "Predicted"

    cm_df.to_csv(REPORT_DIR / "confusion_matrix.csv")

    benign_index = list(classes).index(BENIGN_LABEL)

    actual_benign = int(cm[benign_index, :].sum())
    benign_false_alarms = int(
        cm[benign_index, :].sum() - cm[benign_index, benign_index]
    )

    actual_attacks = int(total_test_records - actual_benign)

    attacks_missed_as_benign = int(
        cm[:, benign_index].sum() - cm[benign_index, benign_index]
    )

    attacks_detected = actual_attacks - attacks_missed_as_benign

    benign_false_alarm_rate = (
        benign_false_alarms / actual_benign
        if actual_benign else 0
    )

    attack_miss_rate = (
        attacks_missed_as_benign / actual_attacks
        if actual_attacks else 0
    )

    attack_detection_recall = (
        attacks_detected / actual_attacks
        if actual_attacks else 0
    )

    attack_summary = pd.DataFrame([
        {
            "metric": "Actual BENIGN records",
            "count": actual_benign,
            "rate": None
        },
        {
            "metric": "BENIGN incorrectly flagged as attack",
            "count": benign_false_alarms,
            "rate": benign_false_alarm_rate
        },
        {
            "metric": "Actual attack records",
            "count": actual_attacks,
            "rate": None
        },
        {
            "metric": "Attacks missed as BENIGN",
            "count": attacks_missed_as_benign,
            "rate": attack_miss_rate
        },
        {
            "metric": "Attacks detected as non-BENIGN",
            "count": attacks_detected,
            "rate": attack_detection_recall
        }
    ])

    attack_summary.to_csv(
        REPORT_DIR / "attack_detection_summary.csv",
        index=False
    )

    # Rare classes: test support of 1,000 or fewer.
    class_rows = report_df.loc[
        report_df.index.isin(classes)
    ].copy()

    rare_classes = class_rows[
        class_rows["support"] <= RARE_CLASS_THRESHOLD
    ].copy()

    rare_classes.to_csv(
        REPORT_DIR / "rare_class_performance.csv"
    )

    # -------------------------------------------------
    # 6. Save confusion matrix plot and metadata
    # -------------------------------------------------
    print("\n[6/6] Saving final reports...")

    fig, ax = plt.subplots(figsize=(16, 13))

    image = ax.imshow(cm, aspect="auto")

    ax.set_title("SentinelX - Final Test Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))

    ax.set_xticklabels(classes, rotation=65, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)

    fig.colorbar(image, ax=ax, label="Record Count")

    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=6
                )

    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    metadata = {
        "evaluation_time_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(MODEL_FILE.relative_to(ROOT)),
        "model_type": type(model).__name__,
        "dataset": str(DATA_FILE.relative_to(ROOT)),
        "test_split_value": TEST_SPLIT,
        "test_records_evaluated": total_test_records,
        "feature_count": len(feature_columns),
        "class_count": len(classes),
        "classes": classes.tolist(),
        "batch_size": CHUNK_SIZE,
        "preprocessing": (
            "Numeric conversion, infinity-to-NaN; "
            "HistGradientBoosting native missing-value handling."
        ),
        "test_data_used_for_training_or_tuning": False,
        "metrics_file": "final_metrics.csv"
    }

    with open(
        REPORT_DIR / "evaluation_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    # -------------------------------------------------
    # Final output
    # -------------------------------------------------
    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION RESULTS")
    print("=" * 70)

    print(metrics.to_string(index=False))

    print("\nSecurity metrics:")
    print(attack_summary.to_string(index=False))

    print("\nReports saved to:", REPORT_DIR)

    print("\nFinal test evaluation completed successfully!")


if __name__ == "__main__":
    main()