
from pathlib import Path
import gc
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_FILE = (
    ROOT / "data" / "models" / "resampling_experiments"
    / "hyperparameter_tuning" / "higher_capacity.joblib"
)

OUTPUT_DIR = ROOT / "reports" / "xai"
PLOT_DIR = OUTPUT_DIR / "plots"
INDIVIDUAL_DIR = OUTPUT_DIR / "individual_predictions"

CHUNK_SIZE = 50_000
BACKGROUND_LIMIT = 30
EXPLANATION_LIMIT = 8
TOP_FEATURES = 20
RANDOM_STATE = 42

for folder in [OUTPUT_DIR, PLOT_DIR, INDIVIDUAL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def read_explanation_samples(assignments):
    print("\n[1/5] Collecting training background and validation samples...")

    background_parts = []
    validation_parts = []

    feature_columns = None
    row_offset = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE),
        start=1
    ):
        chunk.columns = chunk.columns.str.strip()

        if feature_columns is None:
            feature_columns = [
                col for col in chunk.columns
                if col.lower() not in ("label", "source_file")
            ]

        end_offset = row_offset + len(chunk)
        split_values = assignments[row_offset:end_offset]

        if len(split_values) != len(chunk):
            raise ValueError("Dataset and split assignments do not match.")

        train = chunk.loc[split_values == 0]
        validation = chunk.loc[split_values == 1]

        if not train.empty:
            background_parts.append(
                train.sample(
                    n=min(2, len(train)),
                    random_state=RANDOM_STATE + chunk_number
                )
            )

        if not validation.empty:
            validation_parts.append(
                validation.sample(
                    n=min(2, len(validation)),
                    random_state=RANDOM_STATE + chunk_number
                )
            )

        row_offset = end_offset

    if row_offset != len(assignments):
        raise ValueError("Not all dataset rows were processed.")

    background = pd.concat(background_parts, ignore_index=True)
    validation = pd.concat(validation_parts, ignore_index=True)

    background = background.sample(
        n=min(BACKGROUND_LIMIT, len(background)),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    validation = validation.sample(
        n=min(EXPLANATION_LIMIT, len(validation)),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("Background records:", len(background))
    print("Validation explanation records:", len(validation))
    print("Features:", len(feature_columns))

    return background, validation, feature_columns


def prepare_features(frame, feature_columns):
    X = frame[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    return X.to_numpy(dtype=np.float32)


def normalize_shap_values(values):
    if isinstance(values, list):
        return np.stack(values, axis=-1)

    values = np.asarray(values)

    if values.ndim == 2:
        values = values[:, :, np.newaxis]

    if values.ndim != 3:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    return values


def save_global_importance(values, feature_columns):
    print("\n[3/5] Calculating global feature importance...")

    global_scores = np.mean(np.abs(values), axis=(0, 2))

    report = pd.DataFrame({
        "feature": feature_columns,
        "mean_absolute_shap": global_scores
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    report.to_csv(
        OUTPUT_DIR / "shap_global_importance.csv",
        index=False
    )

    top = report.head(TOP_FEATURES).sort_values(
        "mean_absolute_shap"
    )

    plt.figure(figsize=(11, 8))
    plt.barh(
        top["feature"],
        top["mean_absolute_shap"]
    )
    plt.xlabel("Mean absolute SHAP value")
    plt.title("SentinelX - Global SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "shap_global_importance.png",
        dpi=200
    )
    plt.close()

    return report


def save_classwise_importance(values, feature_columns, classes):
    print("\n[4/5] Calculating class-wise feature importance...")

    rows = []

    for class_index, class_name in enumerate(classes):
        scores = np.mean(
            np.abs(values[:, :, class_index]),
            axis=0
        )

        for feature, score in zip(feature_columns, scores):
            rows.append({
                "traffic_class": str(class_name),
                "feature": feature,
                "mean_absolute_shap": float(score)
            })

    report = pd.DataFrame(rows).sort_values(
        ["traffic_class", "mean_absolute_shap"],
        ascending=[True, False]
    )

    report.to_csv(
        OUTPUT_DIR / "shap_classwise_importance.csv",
        index=False
    )

    return report


def save_individual_explanations(
    values,
    X_explain,
    validation,
    feature_columns,
    classes,
    model
):
    print("\n[5/5] Creating individual prediction explanations...")

    predictions = model.predict(X_explain)
    probabilities = model.predict_proba(X_explain)

    prediction_rows = []

    for row_index, predicted_class in enumerate(predictions):
        class_index = list(classes).index(predicted_class)

        prediction_rows.append({
            "record_number": row_index + 1,
            "actual_class": str(validation.iloc[row_index]["Label"]),
            "predicted_class": str(predicted_class),
            "prediction_confidence": float(
                probabilities[row_index, class_index]
            )
        })

        contributions = values[row_index, :, class_index]

        explanation = pd.DataFrame({
            "feature": feature_columns,
            "feature_value": X_explain[row_index],
            "shap_contribution": contributions
        })

        explanation["absolute_contribution"] = (
            explanation["shap_contribution"].abs()
        )

        explanation = explanation.sort_values(
            "absolute_contribution",
            ascending=False
        )

        explanation.to_csv(
            INDIVIDUAL_DIR / f"prediction_{row_index + 1:02d}.csv",
            index=False
        )

    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_DIR / "individual_prediction_summary.csv",
        index=False
    )


def main():
    print("=" * 75)
    print("SENTINELX - EXPLAINABLE AI")
    print("=" * 75)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    assignments = np.load(
        ASSIGNMENT_FILE,
        mmap_mode="r"
    )

    if set(np.unique(assignments).tolist()) != {0, 1, 2}:
        raise ValueError("Unexpected split assignment values.")

    print("Split mapping verified: 0=train, 1=validation, 2=test")

    model = joblib.load(MODEL_FILE)

    background, validation, feature_columns = (
        read_explanation_samples(assignments)
    )

    if len(feature_columns) != model.n_features_in_:
        raise ValueError(
            f"Feature mismatch: dataset has {len(feature_columns)}, "
            f"model expects {model.n_features_in_}"
        )

    X_background = prepare_features(
        background, feature_columns
    )

    X_explain = prepare_features(
        validation, feature_columns
    )

    print("\n[2/5] Building model-agnostic SHAP explainer...")

    def predict_probabilities(data):
        return model.predict_proba(
            np.asarray(data, dtype=np.float32)
        )

    explainer = shap.Explainer(
        predict_probabilities,
        X_background,
        algorithm="permutation"
    )

    max_evaluations = 2 * len(feature_columns) + 1

    print("SHAP evaluations per record:", max_evaluations)

    explanation = explainer(
        X_explain,
        max_evals=max_evaluations
    )

    values = normalize_shap_values(explanation.values)
    classes = model.classes_

    if values.shape[2] != len(classes):
        raise ValueError(
            "SHAP output classes do not match model classes."
        )

    global_report = save_global_importance(
        values, feature_columns
    )

    save_classwise_importance(
        values, feature_columns, classes
    )

    save_individual_explanations(
        values,
        X_explain,
        validation,
        feature_columns,
        classes,
        model
    )

    metadata = {
        "model": MODEL_FILE.name,
        "explainer": "SHAP permutation explainer",
        "background_records": len(background),
        "explained_validation_records": len(validation),
        "feature_count": len(feature_columns),
        "class_count": len(classes),
        "test_split_used": False,
        "top_features": global_report.head(10)["feature"].tolist()
    }

    with open(OUTPUT_DIR / "xai_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 75)
    print("EXPLAINABLE AI COMPLETED")
    print("=" * 75)

    print("\nTop 10 features:")
    print(global_report.head(10).to_string(index=False))

    print("\nReports saved in:", OUTPUT_DIR)
    print("Test split was not used.")

    del explanation, values, explainer
    gc.collect()


if __name__ == "__main__":
    main()
