
from pathlib import Path
import gc
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
MASTER_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_DIR = ROOT / "data" / "models"
REPORT_DIR = ROOT / "reports" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000
RANDOM_STATE = 42

# Class-aware sampling limits.
BENIGN_LIMIT = 30_000
OTHER_CLASS_LIMIT = 10_000
PER_CHUNK_CLASS_SAMPLE = 400

print("=" * 70)
print("SENTINELX - TREE-BASED MODEL TRAINING")
print("=" * 70)

if not MASTER_FILE.exists():
    raise FileNotFoundError(f"Master dataset not found: {MASTER_FILE}")

if not ASSIGNMENT_FILE.exists():
    raise FileNotFoundError(f"Split assignments not found: {ASSIGNMENT_FILE}")

assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

if len(assignments) == 0:
    raise ValueError("Split assignment file is empty.")

print(f"\nTotal split assignments: {len(assignments):,}")

# ---------------------------------------------------------
# STEP 1: BUILD A CLASS-AWARE SAMPLE FROM TRAINING ROWS
# ---------------------------------------------------------

print("\nStep 1: Creating a class-aware training sample...")

candidate_parts = []
feature_columns = None
row_position = 0
rng = np.random.default_rng(RANDOM_STATE)

for chunk_number, chunk in enumerate(
    pd.read_csv(MASTER_FILE, chunksize=CHUNK_SIZE), start=1
):
    chunk_end = row_position + len(chunk)

    if chunk_end > len(assignments):
        raise ValueError(
            "More master dataset rows than split assignments. "
            "Check that the master dataset and assignment file match."
        )

    chunk_assignments = np.asarray(
        assignments[row_position:chunk_end]
    )

    if feature_columns is None:
        feature_columns = [
            col for col in chunk.columns
            if col not in ("Label", "source_file")
        ]

        if "Label" not in chunk.columns:
            raise ValueError("The master dataset has no Label column.")

    train_mask = chunk_assignments == 0
    train_chunk = chunk.loc[train_mask].copy()

    if not train_chunk.empty:
        for col in feature_columns:
            train_chunk[col] = pd.to_numeric(
                train_chunk[col], errors="coerce"
            )

        train_chunk.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Take a small random sample per class from each chunk.
        for label, group in train_chunk.groupby("Label", sort=False):
            take = min(PER_CHUNK_CLASS_SAMPLE, len(group))

            sampled = group.sample(
                n=take,
                random_state=RANDOM_STATE + chunk_number
            )

            candidate_parts.append(
                sampled[feature_columns + ["Label"]]
            )

    row_position = chunk_end

    if chunk_number % 10 == 0:
        print(f"  Processed {row_position:,} rows...")

if row_position != len(assignments):
    raise ValueError(
        f"Row count mismatch: dataset={row_position:,}, "
        f"assignments={len(assignments):,}"
    )

if not candidate_parts:
    raise ValueError("No training samples were collected.")

candidates = pd.concat(candidate_parts, ignore_index=True)
del candidate_parts
gc.collect()

print(f"\nCandidate samples collected: {len(candidates):,}")

# Apply final per-class limits.
balanced_parts = []

for label, group in candidates.groupby("Label", sort=False):
    limit = BENIGN_LIMIT if str(label).strip() == "BENIGN" else OTHER_CLASS_LIMIT
    take = min(limit, len(group))

    balanced_parts.append(
        group.sample(n=take, random_state=RANDOM_STATE)
    )

train_sample = pd.concat(balanced_parts, ignore_index=True)
train_sample = train_sample.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

del candidates, balanced_parts
gc.collect()

X_train = train_sample[feature_columns]
y_train = train_sample["Label"].astype(str)

print(f"Final training sample: {len(train_sample):,} rows")
print(f"Number of features: {len(feature_columns)}")
print(f"Number of classes: {y_train.nunique()}")

print("\nTraining sample class distribution:")
print(y_train.value_counts().to_string())

# ---------------------------------------------------------
# STEP 2: IMPUTE MISSING VALUES
# ---------------------------------------------------------

print("\nStep 2: Preparing features...")

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train).astype(np.float32)

del X_train, train_sample
gc.collect()

print(f"Prepared training matrix: {X_train_imputed.shape}")

# ---------------------------------------------------------
# STEP 3: LOAD THE VALIDATION SPLIT
# ---------------------------------------------------------

print("\nStep 3: Loading validation data...")

validation_parts = []
row_position = 0

for chunk in pd.read_csv(MASTER_FILE, chunksize=CHUNK_SIZE):
    chunk_end = row_position + len(chunk)
    chunk_assignments = np.asarray(assignments[row_position:chunk_end])

    validation_chunk = chunk.loc[chunk_assignments == 1].copy()

    if not validation_chunk.empty:
        for col in feature_columns:
            validation_chunk[col] = pd.to_numeric(
                validation_chunk[col], errors="coerce"
            )

        validation_chunk.replace(
            [np.inf, -np.inf], np.nan, inplace=True
        )

        validation_parts.append(
            validation_chunk[feature_columns + ["Label"]]
        )

    row_position = chunk_end

validation_data = pd.concat(validation_parts, ignore_index=True)
del validation_parts
gc.collect()

X_validation = imputer.transform(
    validation_data[feature_columns]
).astype(np.float32)

y_validation = validation_data["Label"].astype(str).to_numpy()

print(f"Validation rows: {len(y_validation):,}")
print(f"Validation features: {X_validation.shape[1]}")

# ---------------------------------------------------------
# STEP 4: DEFINE MODELS
# ---------------------------------------------------------

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=60,
        max_depth=24,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=80,
        max_depth=24,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

# ---------------------------------------------------------
# STEP 5: TRAIN AND EVALUATE EACH MODEL
# ---------------------------------------------------------

print("\nStep 4: Training and evaluating tree models...")

comparison_rows = []

for model_name, model in models.items():
    safe_name = model_name.lower().replace(" ", "_")

    print("\n" + "-" * 65)
    print(f"Training: {model_name}")
    print("-" * 65)

    model.fit(X_train_imputed, y_train)

    # Save before evaluation so a later evaluation error
    # does not force the model to be trained again.
    model_path = MODEL_DIR / f"{safe_name}.joblib"

    joblib.dump(
        {
            "model": model,
            "imputer": imputer,
            "feature_columns": feature_columns,
            "model_name": model_name,
        },
        model_path,
        compress=3,
    )

    print(f"Model saved: {model_path}")

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)

    report = classification_report(
        y_validation,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        REPORT_DIR / f"{safe_name}_classification_report.csv"
    )

    labels = sorted(set(y_validation) | set(predictions))

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(
        REPORT_DIR / f"{safe_name}_confusion_matrix.csv"
    )

    weighted = report.get("weighted avg", {})

    comparison_rows.append({
        "Model": model_name,
        "Validation Accuracy": accuracy,
        "Weighted Precision": weighted.get("precision", 0),
        "Weighted Recall": weighted.get("recall", 0),
        "Weighted F1": weighted.get("f1-score", 0),
    })

    print(f"Validation accuracy: {accuracy:.4f}")
    print(f"Weighted F1 score: {weighted.get('f1-score', 0):.4f}")

    del predictions, model
    gc.collect()

# ---------------------------------------------------------
# STEP 6: SAVE COMPARISON REPORT
# ---------------------------------------------------------

comparison = pd.DataFrame(comparison_rows)
comparison = comparison.sort_values(
    "Weighted F1", ascending=False
)

comparison_path = REPORT_DIR / "tree_model_comparison.csv"
comparison.to_csv(comparison_path, index=False)

print("\n" + "=" * 70)
print("TREE MODEL COMPARISON")
print("=" * 70)
print(comparison.to_string(index=False))

print("\nBest model based on validation weighted F1:")
print(comparison.iloc[0]["Model"])

print("\nReports saved in:", REPORT_DIR)
print("Models saved in:", MODEL_DIR)

print("\nTREE MODEL TRAINING COMPLETED!")
