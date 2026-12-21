
from pathlib import Path
import json
import random
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ============================================================
# SENTINELX - PYTORCH DEEP LEARNING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_DIR = ROOT / "data" / "models" / "deep_learning"
REPORT_DIR = ROOT / "reports" / "deep_learning"
PLOT_DIR = REPORT_DIR / "plots"

for folder in [MODEL_DIR, REPORT_DIR, PLOT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
CHUNK_SIZE = 50000
PER_CHUNK_CLASS_SAMPLE = 300
BENIGN_LIMIT = 20000
OTHER_CLASS_LIMIT = 7000

EPOCHS = 25
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
PATIENCE = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

print("=" * 72)
print("SENTINELX - PYTORCH DEEP LEARNING")
print("=" * 72)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Master dataset not found: {DATA_FILE}")

if not ASSIGNMENT_FILE.exists():
    raise FileNotFoundError(f"Split assignment not found: {ASSIGNMENT_FILE}")

# ------------------------------------------------------------
# 1. LOAD TRAINING-ONLY SAMPLE AND VALIDATION DATA
# Split mapping: 0 = train, 1 = validation, 2 = test
# ------------------------------------------------------------

assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

training_parts = []
validation_parts = []
offset = 0
feature_columns = None

print("\n[1/7] Reading dataset in chunks...")

for chunk_number, chunk in enumerate(
    pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE, low_memory=False), start=1
):
    end = offset + len(chunk)

    if end > len(assignments):
        raise ValueError("Split assignment has fewer rows than the master dataset.")

    split = assignments[offset:end]
    offset = end

    if "Label" not in chunk.columns:
        raise ValueError("The master dataset must contain a 'Label' column.")

    if feature_columns is None:
        feature_columns = [
            col for col in chunk.columns
            if col not in ["Label", "source_file"]
        ]

    # Training records only
    train_chunk = chunk.loc[split == 0].copy()

    if not train_chunk.empty:
        sampled_groups = []

        for label, group in train_chunk.groupby("Label", sort=False):
            sampled_groups.append(
                group.sample(
                    n=min(PER_CHUNK_CLASS_SAMPLE, len(group)),
                    random_state=SEED + chunk_number
                )
            )

        if sampled_groups:
            training_parts.append(pd.concat(sampled_groups, ignore_index=True))

    # Keep the full validation split; never read test rows for training.
    validation_chunk = chunk.loc[split == 1].copy()

    if not validation_chunk.empty:
        validation_parts.append(validation_chunk)

    if chunk_number % 10 == 0:
        print(f"  Processed {offset:,} records...")

if offset != len(assignments):
    raise ValueError(
        f"Dataset rows ({offset}) do not match split assignments "
        f"({len(assignments)})."
    )

if not training_parts or not validation_parts:
    raise ValueError("Training or validation data was not found.")

train_df = pd.concat(training_parts, ignore_index=True)
validation_df = pd.concat(validation_parts, ignore_index=True)

# Apply final class-aware limits to the training sample.
balanced_parts = []

for label, group in train_df.groupby("Label", sort=False):
    limit = BENIGN_LIMIT if str(label).strip().upper() == "BENIGN" else OTHER_CLASS_LIMIT
    balanced_parts.append(
        group.sample(n=min(limit, len(group)), random_state=SEED)
    )

train_df = pd.concat(balanced_parts, ignore_index=True)
train_df = train_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

print("Training sample:", f"{len(train_df):,}")
print("Validation records:", f"{len(validation_df):,}")
print("Feature count:", len(feature_columns))
print("Training classes:", train_df["Label"].nunique())

# ------------------------------------------------------------
# 2. PREPARE FEATURES
# ------------------------------------------------------------

print("\n[2/7] Preparing features and labels...")

X_train_df = train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
X_val_df = validation_df[feature_columns].apply(pd.to_numeric, errors="coerce")

X_train_df = X_train_df.replace([np.inf, -np.inf], np.nan)
X_val_df = X_val_df.replace([np.inf, -np.inf], np.nan)

X_train_raw = X_train_df.to_numpy(dtype=np.float32)
X_val_raw = X_val_df.to_numpy(dtype=np.float32)

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train_raw).astype(np.float32)
X_val = imputer.transform(X_val_raw).astype(np.float32)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)

label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(train_df["Label"].astype(str))
class_names = label_encoder.classes_

# Convert validation labels using the training class mapping.
unknown_labels = sorted(
    set(validation_df["Label"].astype(str)) - set(class_names)
)
if unknown_labels:
    raise ValueError(f"Validation contains classes absent from training: {unknown_labels}")

y_val = label_encoder.transform(validation_df["Label"].astype(str))

num_features = X_train.shape[1]
num_classes = len(class_names)

print("Input features:", num_features)
print("Output classes:", num_classes)
print("Classes:", list(class_names))

# ------------------------------------------------------------
# 3. BUILD PYTORCH DATASETS AND MODEL
# ------------------------------------------------------------

print("\n[3/7] Building neural network...")

class TrafficANN(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(64, output_size)
        )

    def forward(self, x):
        return self.network(x)


X_train_tensor = torch.from_numpy(X_train)
y_train_tensor = torch.from_numpy(y_train.astype(np.int64))
X_val_tensor = torch.from_numpy(X_val)
y_val_tensor = torch.from_numpy(y_val.astype(np.int64))

train_dataset = torch.utils.data.TensorDataset(
    X_train_tensor, y_train_tensor
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
    drop_last=True
)

model = TrafficANN(num_features, num_classes).to(DEVICE)

# Moderate inverse-frequency weighting helps minority classes without
# applying the extreme weights produced by direct inverse frequency.
class_counts = np.bincount(y_train, minlength=num_classes)
class_weights = np.sqrt(
    len(y_train) / (num_classes * np.maximum(class_counts, 1))
)
class_weights = class_weights / class_weights.mean()

weights_tensor = torch.tensor(
    class_weights, dtype=torch.float32, device=DEVICE
)

criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001
)

print(model)

# ------------------------------------------------------------
# 4. TRAIN AND VALIDATE
# ------------------------------------------------------------

print("\n[4/7] Training neural network...")

history = {
    "epoch": [],
    "train_loss": [],
    "validation_loss": [],
    "validation_accuracy": [],
    "validation_macro_f1": [],
    "validation_balanced_accuracy": [],
}

best_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0
best_state = None

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    seen = 0

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(DEVICE, non_blocking=True)
        batch_y = batch_y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(batch_X)
        seen += len(batch_X)

    train_loss = running_loss / max(seen, 1)

    model.eval()
    validation_loss_total = 0.0
    validation_seen = 0
    predictions = []

    with torch.no_grad():
        for start in range(0, len(X_val_tensor), BATCH_SIZE):
            batch_X = X_val_tensor[start:start + BATCH_SIZE].to(DEVICE)
            batch_y = y_val_tensor[start:start + BATCH_SIZE].to(DEVICE)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            validation_loss_total += loss.item() * len(batch_X)
            validation_seen += len(batch_X)

            predictions.extend(
                torch.argmax(logits, dim=1).cpu().numpy()
            )

    validation_loss = validation_loss_total / max(validation_seen, 1)
    predictions = np.asarray(predictions)

    val_accuracy = accuracy_score(y_val, predictions)
    val_macro_f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )
    val_balanced_accuracy = balanced_accuracy_score(y_val, predictions)

    history["epoch"].append(epoch)
    history["train_loss"].append(train_loss)
    history["validation_loss"].append(validation_loss)
    history["validation_accuracy"].append(val_accuracy)
    history["validation_macro_f1"].append(val_macro_f1)
    history["validation_balanced_accuracy"].append(val_balanced_accuracy)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Val loss: {validation_loss:.4f} | "
        f"Accuracy: {val_accuracy:.4f} | "
        f"Macro-F1: {val_macro_f1:.4f} | "
        f"Balanced Acc: {val_balanced_accuracy:.4f}"
    )

    if val_macro_f1 > best_f1:
        best_f1 = val_macro_f1
        best_epoch = epoch
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping: no macro-F1 improvement for {PATIENCE} epochs.")
        break

if best_state is None:
    raise RuntimeError("Training did not produce a valid model checkpoint.")

# Restore the best validation checkpoint.
model.load_state_dict(best_state)
model.to(DEVICE)
model.eval()

# ------------------------------------------------------------
# 5. FINAL VALIDATION REPORT
# ------------------------------------------------------------

print("\n[5/7] Generating validation reports...")

final_predictions = []

with torch.no_grad():
    for start in range(0, len(X_val_tensor), BATCH_SIZE):
        batch_X = X_val_tensor[start:start + BATCH_SIZE].to(DEVICE)
        logits = model(batch_X)
        final_predictions.extend(
            torch.argmax(logits, dim=1).cpu().numpy()
        )

final_predictions = np.asarray(final_predictions)

report = classification_report(
    y_val,
    final_predictions,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "ann_validation_classification_report.csv"
)

matrix = confusion_matrix(
    y_val, final_predictions, labels=np.arange(num_classes)
)

pd.DataFrame(
    matrix, index=class_names, columns=class_names
).to_csv(REPORT_DIR / "ann_validation_confusion_matrix.csv")

summary = pd.DataFrame([{
    "model": "PyTorch ANN",
    "best_epoch": best_epoch,
    "validation_records": len(y_val),
    "accuracy": accuracy_score(y_val, final_predictions),
    "balanced_accuracy": balanced_accuracy_score(y_val, final_predictions),
    "macro_f1": f1_score(
        y_val, final_predictions, average="macro", zero_division=0
    ),
    "weighted_f1": f1_score(
        y_val, final_predictions, average="weighted", zero_division=0
    ),
}])

summary.to_csv(REPORT_DIR / "ann_validation_summary.csv", index=False)

# ------------------------------------------------------------
# 6. SAVE MODEL, PREPROCESSING AND TRAINING HISTORY
# ------------------------------------------------------------

print("\n[6/7] Saving model and preprocessing artifacts...")

torch.save(
    {
        "model_state_dict": model.cpu().state_dict(),
        "input_size": num_features,
        "output_size": num_classes,
        "class_names": list(class_names),
        "best_epoch": best_epoch,
        "validation_macro_f1": best_f1,
    },
    MODEL_DIR / "sentinelx_ann.pth"
)

joblib.dump(
    {
        "feature_columns": feature_columns,
        "imputer": imputer,
        "scaler": scaler,
        "label_encoder": label_encoder,
    },
    MODEL_DIR / "ann_preprocessing.joblib"
)

pd.DataFrame(history).to_csv(
    REPORT_DIR / "ann_training_history.csv", index=False
)

metadata = {
    "model": "SentinelX PyTorch ANN",
    "device": str(DEVICE),
    "features": num_features,
    "classes": list(class_names),
    "training_sample_records": len(y_train),
    "validation_records": len(y_val),
    "best_epoch": best_epoch,
    "best_validation_macro_f1": float(best_f1),
    "test_split_used": False,
    "split_mapping": {
        "0": "train",
        "1": "validation",
        "2": "test"
    }
}

with open(REPORT_DIR / "ann_metadata.json", "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

# ------------------------------------------------------------
# 7. CREATE TRAINING CURVES
# ------------------------------------------------------------

print("\n[7/7] Creating training plots...")

history_df = pd.DataFrame(history)

plt.figure(figsize=(10, 5))
plt.plot(history_df["epoch"], history_df["train_loss"], label="Training loss")
plt.plot(history_df["epoch"], history_df["validation_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("SentinelX ANN - Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_DIR / "ann_loss_curve.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(history_df["epoch"], history_df["validation_macro_f1"], label="Macro F1")
plt.plot(
    history_df["epoch"],
    history_df["validation_balanced_accuracy"],
    label="Balanced accuracy"
)
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("SentinelX ANN - Validation Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_DIR / "ann_validation_metrics.png", dpi=200)
plt.close()

print("\n" + "=" * 72)
print("DEEP LEARNING TRAINING COMPLETED")
print("=" * 72)
print(summary.to_string(index=False))
print("\nBest epoch:", best_epoch)
print("Best validation macro-F1:", round(best_f1, 5))
print("Model saved:", MODEL_DIR / "sentinelx_ann.pth")
print("Reports saved:", REPORT_DIR)
print("\nTest split was not used.")
