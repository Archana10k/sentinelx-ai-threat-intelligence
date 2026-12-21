
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MASTER = DATA / "master_dataset.csv"
OUTPUT = ROOT / "reports" / "eda"

OUTPUT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000
SAMPLE_LIMIT = 100_000

def main():
    print("=" * 65)
    print("SENTINELX - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    if not MASTER.exists():
        raise FileNotFoundError(
            "Master dataset not found. Run build_master_dataset.py first."
        )

    label_counts = {}
    missing_counts = {}
    source_counts = {}
    total_rows = 0
    sample_parts = []
    columns = None

    # Read dataset in chunks to reduce memory usage.
    for chunk in pd.read_csv(
        MASTER,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        if columns is None:
            columns = chunk.columns.tolist()
            missing_counts = {c: 0 for c in columns}

        total_rows += len(chunk)

        for col in columns:
            missing_counts[col] += int(chunk[col].isna().sum())

        for label, count in chunk["Label"].value_counts(
            dropna=False
        ).items():
            key = str(label)
            label_counts[key] = label_counts.get(key, 0) + int(count)

        for source, count in chunk["source_file"].value_counts().items():
            source_counts[source] = (
                source_counts.get(source, 0) + int(count)
            )

        remaining = SAMPLE_LIMIT - sum(
            len(part) for part in sample_parts
        )

        if remaining > 0:
            sample_parts.append(chunk.head(remaining).copy())

    sample = pd.concat(sample_parts, ignore_index=True)

    # Convert feature columns to numeric for statistical analysis.
    feature_columns = [
        c for c in sample.columns
        if c not in ["Label", "source_file"]
    ]

    for col in feature_columns:
        sample[col] = pd.to_numeric(sample[col], errors="coerce")

    numeric_columns = sample[feature_columns].select_dtypes(
        include=np.number
    ).columns.tolist()

    # 1. Dataset overview.
    overview = pd.DataFrame({
        "Metric": [
            "Total records",
            "Total columns",
            "Numerical features",
            "Sample size",
            "Number of labels",
            "Number of source files"
        ],
        "Value": [
            total_rows,
            len(columns),
            len(numeric_columns),
            len(sample),
            len(label_counts),
            len(source_counts)
        ]
    })

    overview.to_csv(OUTPUT / "dataset_overview.csv", index=False)

    # 2. Label distribution.
    labels = pd.DataFrame(
        list(label_counts.items()),
        columns=["Label", "Count"]
    ).sort_values("Count", ascending=False)

    labels["Percentage"] = (
        labels["Count"] / total_rows * 100
    ).round(3)

    labels.to_csv(OUTPUT / "label_distribution.csv", index=False)

    plt.figure(figsize=(13, 7))
    sns.barplot(data=labels, x="Label", y="Count")
    plt.title("CICIDS2017 - Traffic Label Distribution")
    plt.xlabel("Traffic Label")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=70, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT / "01_label_distribution.png", dpi=200)
    plt.close()

    # 3. Missing values.
    missing = pd.DataFrame(
        list(missing_counts.items()),
        columns=["Feature", "Missing_Count"]
    )

    missing["Missing_Percentage"] = (
        missing["Missing_Count"] / total_rows * 100
    ).round(4)

    missing = missing.sort_values(
        "Missing_Count", ascending=False
    )

    missing.to_csv(OUTPUT / "missing_values.csv", index=False)

    missing_plot = missing[missing["Missing_Count"] > 0]

    if not missing_plot.empty:
        plt.figure(figsize=(12, 6))
        sns.barplot(
            data=missing_plot.head(20),
            x="Feature",
            y="Missing_Count"
        )
        plt.title("Top Features With Missing Values")
        plt.xticks(rotation=70, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT / "02_missing_values.png", dpi=200)
        plt.close()

    # 4. Numerical statistics.
    stats = sample[numeric_columns].describe().T
    stats.to_csv(OUTPUT / "numerical_statistics.csv")

    # 5. Feature distributions.
    selected_features = [
        c for c in numeric_columns
        if sample[c].nunique(dropna=True) > 1
    ][:8]

    for index, feature in enumerate(selected_features, start=1):
        values = sample[feature].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if values.empty:
            continue

        plt.figure(figsize=(9, 5))
        sns.histplot(values.clip(
            lower=values.quantile(0.01),
            upper=values.quantile(0.99)
        ), bins=50, kde=True)

        plt.title(f"Distribution: {feature}")
        plt.xlabel(feature)
        plt.tight_layout()
        plt.savefig(
            OUTPUT / f"03_feature_distribution_{index}.png",
            dpi=180
        )
        plt.close()

    # 6. Correlation analysis.
    correlation = sample[numeric_columns].corr()
    correlation.to_csv(OUTPUT / "correlation_matrix.csv")

    # Plot the 15 most variable features.
    variances = sample[numeric_columns].var().dropna()
    top_features = variances.nlargest(15).index.tolist()

    if len(top_features) >= 2:
        plt.figure(figsize=(13, 10))
        sns.heatmap(
            sample[top_features].corr(),
            cmap="coolwarm",
            center=0
        )
        plt.title("Correlation Heatmap - Top Variable Features")
        plt.tight_layout()
        plt.savefig(
            OUTPUT / "04_correlation_heatmap.png",
            dpi=200
        )
        plt.close()

    # 7. IQR outlier analysis on the sample.
    outlier_results = []

    for feature in numeric_columns:
        values = sample[feature].replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if len(values) < 10:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(((values < lower) | (values > upper)).sum())

        outlier_results.append({
            "Feature": feature,
            "Outlier_Count_In_Sample": count,
            "Sample_Count": len(values),
            "Lower_Bound": lower,
            "Upper_Bound": upper,
            "Outlier_Percentage": round(
                count / len(values) * 100, 3
            )
        })

    outliers = pd.DataFrame(outlier_results)
    outliers.to_csv(OUTPUT / "outlier_analysis.csv", index=False)

    # 8. Source file distribution.
    sources = pd.DataFrame(
        list(source_counts.items()),
        columns=["Source_File", "Count"]
    ).sort_values("Count", ascending=False)

    sources.to_csv(OUTPUT / "source_distribution.csv", index=False)

    plt.figure(figsize=(12, 6))
    sns.barplot(data=sources, x="Source_File", y="Count")
    plt.title("Records Per Source Dataset")
    plt.xticks(rotation=70, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT / "05_source_distribution.png", dpi=200)
    plt.close()

    # 9. Save concise text report.
    with open(OUTPUT / "EDA_summary.txt", "w", encoding="utf-8") as f:
        f.write("SENTINELX - EDA SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Total records: {total_rows:,}\n")
        f.write(f"Total columns: {len(columns)}\n")
        f.write(f"Numerical features: {len(numeric_columns)}\n")
        f.write(f"Labels: {len(label_counts)}\n")
        f.write(f"Sample size: {len(sample):,}\n\n")

        f.write("LABEL DISTRIBUTION\n")
        f.write(labels.to_string(index=False))
        f.write("\n\nMISSING VALUES\n")
        f.write(missing[missing["Missing_Count"] > 0].to_string(
            index=False
        ))
        f.write("\n\nOUTLIER ANALYSIS (SAMPLE)\n")
        f.write(outliers.to_string(index=False))

    print("\nEDA completed successfully!")
    print("Total records:", f"{total_rows:,}")
    print("Labels:", len(label_counts))
    print("Numerical features:", len(numeric_columns))
    print("Sample used:", f"{len(sample):,}")
    print("\nAll EDA reports saved in:", OUTPUT)

if __name__ == "__main__":
    main()
