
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

MODEL_DIR = ROOT / "data" / "models" / "class_weight_experiments"
REPORT_DIR = ROOT / "reports" / "optimization"

CHUNK_SIZE = 50_000
RANDOM_STATE = 42

BENIGN_LIMIT = 20_000
OTHER_CLASS_LIMIT = 7_000
PER_CHUNK_CLASS_SAMPLE = 300

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_features(frame, feature_columns):
    features = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    return features.to_numpy(dtype=np.float32)


def load_training_sample(assignments):
    print("\n[1/4] Preparing controlled training sample...")

    sampled_parts = []
    class_counts = {}
    feature_columns = None
    row_offset = 0
    total_train_rows = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE), start=1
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

        # Split value 0 means training.
        train_chunk = chunk.loc[split_values == 0].copy()
        row_offset = end_offset

        if train_chunk.empty:
            continue

        total_train_rows += len(train_chunk)

        train_chunk["Label"] = (
            train_chunk["Label"].fillna("UNKNOWN").astype(str).str.strip()
        )

        for label, count in train_chunk["Label"].value_counts().items():
            class_counts[label] = class_counts.get(label, 0) + int(count)

        for _, group in train_chunk.groupby("Label", sort=False):
            sampled_parts.append(
                group.sample(
                    n=min(PER_CHUNK_CLASS_SAMPLE, len(group)),
                    random_state=RANDOM_STATE
                )
            )

        print(
            f"Training rows identified: {total_train_rows:,}",
            end="\r"
        )

    if row_offset != len(assignments):
        raise ValueError("Master dataset and split assignment lengths differ.")

    if not sampled_parts:
        raise ValueError("No training records were sampled.")

    sample = pd.concat(sampled_parts, ignore_index=True)

    final_parts = []
    for label, group in sample.groupby("Label", sort=False):
        limit = BENIGN_LIMIT if label == "BENIGN" else OTHER_CLASS_LIMIT

        if len(group) > limit:
            group = group.sample(n=limit, random_state=RANDOM_STATE)

        final_parts.append(group)

    sample = pd.concat(final_parts, ignore_index=True)
    sample = sample.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    distribution = pd.DataFrame([
        {
            "class": label,
            "full_training_count": count,
            "sample_count": int((sample["Label"] == label).sum())
        }
        for label, count in sorted(class_counts.items())
    ])
    distribution.to_csv(
        REPORT_DIR / "optimization_sample_distribution.csv", index=False
    )

    print(f"\nFull training rows: {total_train_rows:,}")
    print(f"Controlled sample: {len(sample):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Classes: {len(class_counts)}")

    return sample, feature_columns, class_counts


def build_sample_weights(labels, class_counts, strategy):
    total = sum(class_counts.values())
    number_of_classes = len(class_counts)
    class_weights = {}

    for label, count in class_counts.items():
        balanced_weight = total / (number_of_classes * count)

        if strategy == "uniform":
            weight = 1.0
        elif strategy == "moderate":
            weight = min(np.sqrt(balanced_weight), 5.0)
        elif strategy == "balanced":
            weight = min(balanced_weight, 20.0)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        class_weights[label] = float(weight)

    weights = np.asarray(
        [class_weights[label] for label in labels],
        dtype=np.float64
    )
    weights /= weights.mean()

    return weights, class_weights


def evaluate_model(model, feature_columns, assignments, model_name):
    print(f"\nEvaluating {model_name} on validation split...")

    y_true_parts = []
    y_pred_parts = []
    row_offset = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE), start=1
    ):
        chunk.columns = chunk.columns.str.strip()

        end_offset = row_offset + len(chunk)
        split_values = assignments[row_offset:end_offset]

        if len(split_values) != len(chunk):
            raise ValueError("Validation split assignment length mismatch.")

        # Split value 1 means validation. Value 2 (test) is never selected.
        validation_chunk = chunk.loc[split_values == 1].copy()
        row_offset = end_offset

        if validation_chunk.empty:
            continue

        labels = (
            validation_chunk["Label"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
        )

        X = prepare_features(validation_chunk, feature_columns)
        predictions = model.predict(X)

        y_true_parts.extend(labels.tolist())
        y_pred_parts.extend(predictions.tolist())

        print(
            f"Validation records evaluated: {len(y_true_parts):,}",
            end="\r"
        )

        del X, validation_chunk

    if row_offset != len(assignments):
        raise ValueError("Validation pass did not process all dataset rows.")

    if not y_true_parts:
        raise ValueError(
            "No validation rows selected. Expected split value 1."
        )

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
        REPORT_DIR / f"{model_name}_classification_report.csv"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=class_names)
    pd.DataFrame(
        matrix, index=class_names, columns=class_names
    ).to_csv(REPORT_DIR / f"{model_name}_confusion_matrix.csv")

    return {
        "strategy": model_name,
        "validation_records": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred,
            labels=class_names,
            average="macro",
            zero_division=0
        )
    }


def main():
    print("=" * 70)
    print("SENTINELX - CLASS WEIGHT OPTIMIZATION")
    print("=" * 70)

    if not DATA_FILE.exists() or not ASSIGNMENT_FILE.exists():
        raise FileNotFoundError("Master dataset or split assignment is missing.")

    assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

    unique_values = set(np.unique(assignments).tolist())
    if unique_values != {0, 1, 2}:
        raise ValueError(f"Unexpected split values: {unique_values}")

    print("Split mapping verified: 0=train, 1=validation, 2=test")

    sample, feature_columns, class_counts = load_training_sample(assignments)

    X_train = prepare_features(sample, feature_columns)
    y_train = sample["Label"].astype(str).to_numpy()

    strategies = ["uniform", "moderate", "balanced"]
    results = []

    print("\n[2/4] Training and evaluating strategies...")

    for strategy in strategies:
        print("\n" + "-" * 60)
        print(f"STRATEGY: {strategy.upper()}")
        print("-" * 60)

        model_path = MODEL_DIR / f"hist_gradient_{strategy}.joblib"

        if strategy == "uniform" and model_path.exists():
            print("Reusing previously saved uniform model.")
            model = joblib.load(model_path)
        else:
            sample_weights, class_weights = build_sample_weights(
                y_train, class_counts, strategy
            )

            pd.DataFrame([
                {"class": label, "weight": weight}
                for label, weight in class_weights.items()
            ]).to_csv(
                REPORT_DIR / f"{strategy}_class_weights.csv",
                index=False
            )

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

            model.fit(X_train, y_train, sample_weight=sample_weights)
            joblib.dump(model, model_path)
            print(f"Saved model: {model_path}")

            del sample_weights
            gc.collect()

        result = evaluate_model(
            model, feature_columns, assignments, strategy
        )
        results.append(result)

        print("\n", result)

        del model
        gc.collect()

    print("\n[3/4] Saving comparison...")

    comparison = pd.DataFrame(results).sort_values(
        "macro_f1", ascending=False
    )
    comparison.to_csv(
        REPORT_DIR / "class_weight_comparison.csv", index=False
    )

    metadata = {
        "split_mapping": {
            "0": "training",
            "1": "validation",
            "2": "test"
        },
        "test_split_used": False,
        "training_sample_rows": int(len(sample)),
        "features": feature_columns,
        "strategies": strategies,
        "model": "HistGradientBoostingClassifier"
    }

    with open(
        REPORT_DIR / "class_weight_experiment_metadata.json", "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n[4/4] EXPERIMENT COMPLETE")
    print(comparison.to_string(index=False))
    print("\nReports:", REPORT_DIR)
    print("Models:", MODEL_DIR)
    print("Test split was not used.")


if __name__ == "__main__":
    main()
