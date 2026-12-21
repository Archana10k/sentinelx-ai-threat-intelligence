
from pathlib import Path
import gc
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_DIR = ROOT / "data" / "models" / "resampling_experiments"
REPORT_DIR = ROOT / "reports" / "optimization" / "resampling"

CHUNK_SIZE = 50_000
RANDOM_STATE = 42

# Maximum number of BENIGN records in the controlled sample.
BENIGN_LIMIT = 20_000

# Maximum number of records for each attack class.
ATTACK_LIMIT = 7_000

# Target sizes for selected minority classes.
OVERSAMPLE_TARGETS = {
    "Bot": 3_000,
    "Web Attack ï¿½ Brute Force": 3_000,
    "Web Attack � Brute Force": 3_000,
    "Web Attack � XSS": 3_000,
    "Web Attack ï¿½ XSS": 3_000,
    "SSH-Patator": 4_000,
    "FTP-Patator": 4_000,
}

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_training_sample(assignments):
    print("\n[1/5] Reading training split...")

    sampled_parts = []
    feature_columns = None
    row_offset = 0
    total_train_rows = 0
    full_counts = {}

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE),
        start=1
    ):
        chunk.columns = chunk.columns.str.strip()

        if feature_columns is None:
            feature_columns = [
                c for c in chunk.columns
                if c.lower() not in ("label", "source_file")
            ]

        end_offset = row_offset + len(chunk)
        split_values = assignments[row_offset:end_offset]

        if len(split_values) != len(chunk):
            raise ValueError("Split assignment length mismatch.")

        train = chunk.loc[split_values == 0].copy()
        row_offset = end_offset

        if train.empty:
            continue

        total_train_rows += len(train)
        train["Label"] = (
            train["Label"].fillna("UNKNOWN").astype(str).str.strip()
        )

        for label, count in train["Label"].value_counts().items():
            full_counts[label] = full_counts.get(label, 0) + int(count)

        # Per-chunk sampling to keep memory usage controlled.
        for label, group in train.groupby("Label", sort=False):
            selected = group.sample(
                n=min(300, len(group)),
                random_state=RANDOM_STATE
            )
            sampled_parts.append(selected)

        print(
            f"Training rows identified: {total_train_rows:,}",
            end="\r"
        )

    if row_offset != len(assignments):
        raise ValueError("Dataset and split assignment lengths differ.")

    if not sampled_parts:
        raise ValueError("No training samples found.")

    sample = pd.concat(sampled_parts, ignore_index=True)

    print("\nApplying final class caps...")

    capped_parts = []

    for label, group in sample.groupby("Label", sort=False):
        limit = BENIGN_LIMIT if label == "BENIGN" else ATTACK_LIMIT

        if len(group) > limit:
            group = group.sample(n=limit, random_state=RANDOM_STATE)

        capped_parts.append(group)

    sample = pd.concat(capped_parts, ignore_index=True)
    sample = sample.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    distribution = pd.DataFrame([
        {
            "class": label,
            "full_training_count": count,
            "sample_count_before_resampling": int(
                (sample["Label"] == label).sum()
            )
        }
        for label, count in sorted(full_counts.items())
    ])

    distribution.to_csv(
        REPORT_DIR / "original_sample_distribution.csv",
        index=False
    )

    print(f"\nFull training records: {total_train_rows:,}")
    print(f"Controlled sample: {len(sample):,}")
    print(f"Feature count: {len(feature_columns)}")

    return sample, feature_columns


def create_resampled_data(sample, strategy):
    print(f"\nPreparing strategy: {strategy}")

    parts = []

    for label, group in sample.groupby("Label", sort=False):
        original_count = len(group)

        if strategy == "original":
            target = original_count

        elif strategy == "undersample":
            if label == "BENIGN":
                target = min(original_count, 8_000)
            else:
                target = original_count

        elif strategy == "oversample":
            target = min(
                max(original_count, OVERSAMPLE_TARGETS.get(label, original_count)),
                7_000
            )

        elif strategy == "combined":
            if label == "BENIGN":
                target = min(original_count, 8_000)
            else:
                target = min(
                    max(
                        original_count,
                        OVERSAMPLE_TARGETS.get(label, original_count)
                    ),
                    7_000
                )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if target < original_count:
            selected = group.sample(
                n=target,
                replace=False,
                random_state=RANDOM_STATE
            )

        elif target > original_count:
            selected = group.sample(
                n=target,
                replace=True,
                random_state=RANDOM_STATE
            )

        else:
            selected = group

        parts.append(selected)

    result = pd.concat(parts, ignore_index=True)
    result = result.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    return result


def prepare_features(frame, feature_columns):
    X = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.to_numpy(dtype=np.float32)


def evaluate_model(model, feature_columns, assignments, strategy):
    print(f"\nEvaluating {strategy} on validation data...")

    y_true_parts = []
    y_pred_parts = []
    row_offset = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE),
        start=1
    ):
        chunk.columns = chunk.columns.str.strip()

        end_offset = row_offset + len(chunk)
        split_values = assignments[row_offset:end_offset]

        if len(split_values) != len(chunk):
            raise ValueError("Validation split assignment mismatch.")

        validation = chunk.loc[split_values == 1].copy()
        row_offset = end_offset

        if validation.empty:
            continue

        y_true = (
            validation["Label"].fillna("UNKNOWN").astype(str).str.strip()
        )

        X = prepare_features(validation, feature_columns)
        predictions = model.predict(X)

        y_true_parts.extend(y_true.tolist())
        y_pred_parts.extend(predictions.tolist())

        print(
            f"Validation records evaluated: {len(y_true_parts):,}",
            end="\r"
        )

        del X, validation

    if row_offset != len(assignments):
        raise ValueError("Validation did not process the full dataset.")

    if not y_true_parts:
        raise ValueError("No validation records were selected.")

    y_true = np.asarray(y_true_parts, dtype=object)
    y_pred = np.asarray(y_pred_parts, dtype=object)
    class_names = list(model.classes_)

    report = classification_report(
        y_true,
        y_pred,
        labels=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        REPORT_DIR / f"{strategy}_classification_report.csv"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=class_names)

    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    ).to_csv(
        REPORT_DIR / f"{strategy}_confusion_matrix.csv"
    )

    return {
        "strategy": strategy,
        "validation_records": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=class_names,
            average="macro",
            zero_division=0
        )
    }


def main():
    print("=" * 75)
    print("SENTINELX - CONTROLLED RESAMPLING EXPERIMENT")
    print("=" * 75)

    if not DATA_FILE.exists() or not ASSIGNMENT_FILE.exists():
        raise FileNotFoundError("Dataset or split assignments missing.")

    assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

    unique_values = set(np.unique(assignments).tolist())
    if unique_values != {0, 1, 2}:
        raise ValueError(f"Unexpected split values: {unique_values}")

    print("Split mapping verified: 0=train, 1=validation, 2=test")

    sample, feature_columns = load_training_sample(assignments)

    strategies = [
        "original",
        "undersample",
        "oversample",
        "combined"
    ]

    results = []

    for strategy in strategies:
        print("\n" + "=" * 75)
        print(f"STRATEGY: {strategy.upper()}")
        print("=" * 75)

        resampled = create_resampled_data(sample, strategy)

        resampled["Label"].value_counts().rename_axis(
            "class"
        ).reset_index(
            name="training_count"
        ).to_csv(
            REPORT_DIR / f"{strategy}_training_distribution.csv",
            index=False
        )

        X_train = prepare_features(resampled, feature_columns)
        y_train = resampled["Label"].astype(str).to_numpy()

        model = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=100,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=RANDOM_STATE
        )

        model.fit(X_train, y_train)

        model_path = MODEL_DIR / f"hist_gradient_{strategy}.joblib"
        joblib.dump(model, model_path)

        print(f"Model saved: {model_path}")
        print(f"Training sample size: {len(resampled):,}")

        result = evaluate_model(
            model, feature_columns, assignments, strategy
        )
        results.append(result)

        print("\nResult:", result)

        del model, X_train, y_train, resampled
        gc.collect()

    comparison = pd.DataFrame(results).sort_values(
        "macro_f1", ascending=False
    )

    comparison.to_csv(
        REPORT_DIR / "resampling_comparison.csv",
        index=False
    )

    metadata = {
        "split_mapping": {
            "0": "training",
            "1": "validation",
            "2": "test"
        },
        "test_split_used": False,
        "feature_count": len(feature_columns),
        "strategies": strategies,
        "oversampling_method": "Random duplication of existing training records",
        "synthetic_smote_used": False
    }

    with open(REPORT_DIR / "resampling_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 75)
    print("RESAMPLING EXPERIMENT COMPLETE")
    print("=" * 75)
    print(comparison.to_string(index=False))
    print("\nReports saved in:", REPORT_DIR)
    print("Models saved locally in:", MODEL_DIR)
    print("Test split was not used.")


if __name__ == "__main__":
    main()
