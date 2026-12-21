
from pathlib import Path
import gc

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from optimize_resampling import (
    ASSIGNMENT_FILE,
    MODEL_DIR,
    REPORT_DIR,
    load_training_sample,
    create_resampled_data,
    prepare_features,
    evaluate_model,
)

TUNING_DIR = Path(__file__).resolve().parents[1] / "reports" / "optimization" / "hyperparameter_tuning"
TUNING_MODEL_DIR = MODEL_DIR / "hyperparameter_tuning"

TUNING_DIR.mkdir(parents=True, exist_ok=True)
TUNING_MODEL_DIR.mkdir(parents=True, exist_ok=True)

CONFIGURATIONS = {
    "baseline": {
        "learning_rate": 0.1,
        "max_iter": 100,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "min_samples_leaf": 20,
    },
    "regularized": {
        "learning_rate": 0.05,
        "max_iter": 180,
        "max_leaf_nodes": 31,
        "l2_regularization": 2.0,
        "min_samples_leaf": 20,
    },
    "higher_capacity": {
        "learning_rate": 0.08,
        "max_iter": 150,
        "max_leaf_nodes": 47,
        "l2_regularization": 2.0,
        "min_samples_leaf": 30,
    },
}


def main():
    print("=" * 75)
    print("SENTINELX - HISTGRADIENTBOOSTING HYPERPARAMETER TUNING")
    print("=" * 75)

    assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

    if set(np.unique(assignments).tolist()) != {0, 1, 2}:
        raise ValueError("Unexpected split assignment values.")

    print("Verified split mapping: 0=train, 1=validation, 2=test")

    # Build the training sample using training records only.
    sample, feature_columns = load_training_sample(assignments)

    # Use the best currently valid resampling candidate.
    training_data = create_resampled_data(sample, "undersample")

    X_train = prepare_features(training_data, feature_columns)
    y_train = training_data["Label"].astype(str).to_numpy()

    print(f"\nTraining records: {len(y_train):,}")
    print(f"Feature count: {len(feature_columns)}")

    results = []

    for name, parameters in CONFIGURATIONS.items():
        print("\n" + "=" * 75)
        print(f"CONFIGURATION: {name.upper()}")
        print("=" * 75)

        model = HistGradientBoostingClassifier(
            **parameters,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=42,
        )

        model.fit(X_train, y_train)

        model_path = TUNING_MODEL_DIR / f"{name}.joblib"

        # Save before evaluation so evaluation errors don't lose training.
        joblib.dump(model, model_path)
        print(f"Model saved: {model_path}")

        result = evaluate_model(
            model,
            feature_columns,
            assignments,
            f"tuning_{name}",
        )

        result["configuration"] = name
        result["learning_rate"] = parameters["learning_rate"]
        result["max_iter"] = parameters["max_iter"]
        result["max_leaf_nodes"] = parameters["max_leaf_nodes"]
        result["l2_regularization"] = parameters["l2_regularization"]
        result["min_samples_leaf"] = parameters["min_samples_leaf"]

        results.append(result)

        print("\nConfiguration result:")
        print(result)

        del model
        gc.collect()

    comparison = pd.DataFrame(results).sort_values(
        ["macro_f1", "balanced_accuracy"],
        ascending=False,
    )

    comparison.to_csv(
        TUNING_DIR / "hyperparameter_comparison.csv",
        index=False,
    )

    best = comparison.iloc[0].to_dict()

    print("\n" + "=" * 75)
    print("HYPERPARAMETER TUNING COMPLETED")
    print("=" * 75)
    print(comparison.to_string(index=False))
    print("\nBest configuration:", best["configuration"])
    print("Test split was not used.")

    del X_train, y_train, training_data, sample
    gc.collect()


if __name__ == "__main__":
    main()

