
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "models"

MODEL_REPORTS = {
    "SGD Baseline": "validation_sgd_report.csv",
    "Decision Tree": "decision_tree_classification_report.csv",
    "Random Forest": "random_forest_classification_report.csv",
    "Extra Trees": "extra_trees_classification_report.csv",
    "Gradient Boosting": "gradient_boosting_classification_report.csv",
    "Hist Gradient Boosting": "hist_gradient_boosting_classification_report.csv",
}

REQUIRED_METRICS = ["precision", "recall", "f1-score", "support"]


def load_report(model_name, filename):
    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}")

    df = pd.read_csv(path)

    # Support both custom SGD reports and sklearn classification reports.
    if "class" in df.columns:
        df = df.set_index("class")
    else:
        first_column = df.columns[0]
        df = df.set_index(first_column)

    # Normalize metric column names.
    df.columns = [
        str(column).strip().replace("f1_score", "f1-score")
        for column in df.columns
    ]

    missing = [col for col in REQUIRED_METRICS if col not in df.columns]
    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    df.index = df.index.astype(str).str.strip()

    for column in REQUIRED_METRICS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def get_model_summary(model_name, df):
    class_rows = df.loc[
        ~df.index.isin(["accuracy", "macro avg", "weighted avg", "micro avg"])
    ].dropna(subset=["precision", "recall", "f1-score"])

    if class_rows.empty:
        raise ValueError(f"No class-level metrics found for {model_name}")

    total_support = class_rows["support"].sum()

    # Use sklearn aggregate rows when available.
    if "weighted avg" in df.index:
        weighted = df.loc["weighted avg"]
        weighted_precision = weighted["precision"]
        weighted_recall = weighted["recall"]
        weighted_f1 = weighted["f1-score"]
    else:
        weighted_precision = (
            (class_rows["precision"] * class_rows["support"]).sum()
            / total_support
        )
        weighted_recall = (
            (class_rows["recall"] * class_rows["support"]).sum()
            / total_support
        )
        weighted_f1 = (
            (class_rows["f1-score"] * class_rows["support"]).sum()
            / total_support
        )

    if "macro avg" in df.index:
        macro = df.loc["macro avg"]
        macro_precision = macro["precision"]
        macro_recall = macro["recall"]
        macro_f1 = macro["f1-score"]
    else:
        macro_precision = class_rows["precision"].mean()
        macro_recall = class_rows["recall"].mean()
        macro_f1 = class_rows["f1-score"].mean()

    # In single-label multiclass classification, weighted recall equals accuracy.
    if "accuracy" in df.index:
        accuracy = df.loc["accuracy", "f1-score"]
    else:
        accuracy = weighted_recall

    return {
        "model": model_name,
        "accuracy": accuracy,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "number_of_classes": len(class_rows),
        "total_support": total_support,
    }


def main():
    print("=" * 72)
    print("SENTINELX - UNIFIED MODEL COMPARISON")
    print("=" * 72)

    summaries = []
    classwise_results = []

    for model_name, filename in MODEL_REPORTS.items():
        print(f"\nReading: {model_name}")

        df = load_report(model_name, filename)
        summary = get_model_summary(model_name, df)
        summaries.append(summary)

        class_rows = df.loc[
            ~df.index.isin(
                ["accuracy", "macro avg", "weighted avg", "micro avg"]
            )
        ]

        for class_name, row in class_rows.iterrows():
            classwise_results.append({
                "model": model_name,
                "class": class_name,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1_score": row["f1-score"],
                "support": row["support"],
            })

        print(
            f"  Classes: {summary['number_of_classes']} | "
            f"Accuracy: {summary['accuracy']:.4f} | "
            f"Macro F1: {summary['macro_f1']:.4f}"
        )

    comparison = pd.DataFrame(summaries)
    comparison = comparison.sort_values(
        by="macro_f1", ascending=False
    ).reset_index(drop=True)

    classwise = pd.DataFrame(classwise_results)

    comparison_path = REPORT_DIR / "all_model_comparison.csv"
    classwise_path = REPORT_DIR / "classwise_model_comparison.csv"

    comparison.to_csv(comparison_path, index=False)
    classwise.to_csv(classwise_path, index=False)

    # Identify classes that models consistently struggle with.
    weak_classes = (
        classwise.groupby("class")
        .agg(
            average_recall=("recall", "mean"),
            lowest_recall=("recall", "min"),
            highest_recall=("recall", "max"),
            average_f1=("f1_score", "mean"),
            minimum_support=("support", "min"),
            models_below_50_recall=(
                "recall", lambda values: int((values < 0.50).sum())
            ),
        )
        .reset_index()
        .sort_values("average_recall")
    )

    weak_path = REPORT_DIR / "weak_class_analysis.csv"
    weak_classes.to_csv(weak_path, index=False)

    # Plot comparison of macro F1 and accuracy.
    plot_data = comparison.sort_values("macro_f1")

    plt.figure(figsize=(12, 7))
    positions = range(len(plot_data))

    plt.barh(
        [f"{name} - Macro F1" for name in plot_data["model"]],
        plot_data["macro_f1"],
        label="Macro F1",
    )

    plt.xlabel("Score")
    plt.title("SentinelX - Model Comparison by Macro F1")
    plt.xlim(0, 1.05)
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plot_path = REPORT_DIR / "all_model_macro_f1_comparison.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("\n" + "=" * 72)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 72)

    display_columns = [
        "model",
        "accuracy",
        "weighted_f1",
        "macro_f1",
        "macro_recall",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nWeakest classes by average recall:")
    print(
        weak_classes[
            ["class", "average_recall", "models_below_50_recall"]
        ].head(10).to_string(index=False)
    )

    print("\nReports saved:")
    print(comparison_path)
    print(classwise_path)
    print(weak_path)
    print(plot_path)

    print("\nUnified model comparison completed successfully!")


if __name__ == "__main__":
    main()
