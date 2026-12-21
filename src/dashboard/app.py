
import io
import requests
import pandas as pd
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict-csv"
MAX_RECORDS = 10000

st.set_page_config(
    page_title="SentinelX | Threat Intelligence",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ SentinelX")
st.subheader("AI-Powered Network Threat Intelligence")
st.caption("Machine-learning-based network traffic classification")

# Sidebar
st.sidebar.title("System Information")
st.sidebar.write("Model: PyTorch ANN")
st.sidebar.write("Backend: FastAPI")
st.sidebar.write("Classes: 15")
st.sidebar.write("Features: 78")
st.sidebar.info("Maximum records per upload: 10,000")

# API health check
st.sidebar.subheader("Backend Status")

try:
    health = requests.get(
        "http://127.0.0.1:8000/health",
        timeout=5
    )

    if health.status_code == 200:
        health_data = health.json()

        if health_data.get("model_loaded"):
            st.sidebar.success("Model online")
        else:
            st.sidebar.error("Model not loaded")
    else:
        st.sidebar.error("API unavailable")

except requests.RequestException:
    st.sidebar.error("Start the FastAPI backend first.")

st.divider()

st.header("Upload Network Traffic Dataset")

uploaded_file = st.file_uploader(
    "Upload a cleaned CICIDS2017 CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        original_df = pd.read_csv(
            io.BytesIO(uploaded_file.getvalue())
        )

        st.write("### Dataset Preview")

        st.write(
            f"Uploaded file: **{uploaded_file.name}**"
        )

        st.write(
            f"Records: **{len(original_df):,}**"
        )

        st.write(
            f"Columns: **{len(original_df.columns)}**"
        )

        st.dataframe(
            original_df.head(10),
            width="stretch"
        )

        if len(original_df) == 0:
            st.error("The uploaded CSV is empty.")

        elif len(original_df) > MAX_RECORDS:
            st.error(
                "This version supports up to 10,000 records "
                "per upload. Please upload a smaller CSV."
            )

        else:

            if st.button(
                "Analyze Network Traffic",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing network traffic using SentinelX..."
                ):

                    try:
                        response = requests.post(
                            API_URL,
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    "text/csv"
                                )
                            },
                            timeout=300
                        )

                        if response.status_code != 200:
                            st.error(
                                f"API Error ({response.status_code}): "
                                f"{response.text}"
                            )
                            st.stop()

                        predictions = pd.read_csv(
                            io.BytesIO(response.content)
                        )

                        if len(predictions) != len(original_df):
                            st.error(
                                "Prediction count does not match "
                                "the uploaded record count."
                            )
                            st.stop()

                        results = pd.concat(
                            [
                                original_df.reset_index(drop=True),
                                predictions.drop(
                                    columns=["record_number"]
                                ).reset_index(drop=True)
                            ],
                            axis=1
                        )

                        st.session_state["sentinelx_results"] = results
                        st.success(
                            "Network traffic analysis completed!"
                        )

                    except requests.RequestException as error:
                        st.error(
                            f"Could not connect to SentinelX API: {error}"
                        )

    except Exception as error:
        st.error(f"Could not read the uploaded CSV: {error}")


# Display results saved in session state
if "sentinelx_results" in st.session_state:

    results = st.session_state["sentinelx_results"]

    st.divider()
    st.header("Threat Intelligence Results")

    total = len(results)

    benign = int(
        (results["traffic_category"] == "BENIGN").sum()
    )

    malicious = int(
        (results["traffic_category"] == "MALICIOUS").sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{total:,}")
    col2.metric("Benign Traffic", f"{benign:,}")
    col3.metric("Malicious Traffic", f"{malicious:,}")

    st.subheader("Traffic Category Distribution")

    category_counts = (
        results["traffic_category"]
        .value_counts()
        .rename_axis("Category")
        .to_frame("Records")
    )

    st.bar_chart(category_counts)

    st.subheader("Attack Class Distribution")

    class_counts = (
        results["predicted_class"]
        .value_counts()
        .rename_axis("Predicted Class")
        .to_frame("Records")
    )

    st.bar_chart(class_counts)

    st.subheader("Prediction Results")

    display_columns = [
        "predicted_class",
        "traffic_category",
        "model_score"
    ]

    st.dataframe(
        results[display_columns].head(100),
        use_container_width=True
    )

    st.caption(
        "Model scores are uncalibrated softmax scores, "
        "not probabilities or certainty estimates."
    )

    csv_data = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Complete Prediction Report",
        data=csv_data,
        file_name="sentinelx_threat_report.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()

st.caption(
    "SentinelX | AI/ML Network Threat Intelligence Project"
)

# ============================================================
# STAGE 27: EXPLAINABLE AI - SHAP INTEGRATION
# ============================================================

from pathlib import Path

XAI_DIR = Path("reports/xai")

st.divider()
st.header("🧠 Explainable AI - Model Insights")

st.write(
    "Understand which network traffic features influence "
    "SentinelX predictions using SHAP analysis."
)

global_file = XAI_DIR / "shap_global_importance.csv"
classwise_file = XAI_DIR / "shap_classwise_importance.csv"
summary_file = XAI_DIR / "individual_prediction_summary.csv"

# ------------------------------------------------------------
# 1. GLOBAL FEATURE IMPORTANCE
# ------------------------------------------------------------

st.subheader("1. Global Feature Importance")

if global_file.exists():

    global_df = pd.read_csv(global_file)

    if {"feature", "mean_absolute_shap"}.issubset(global_df.columns):

        global_df = global_df.sort_values(
            "mean_absolute_shap",
            ascending=False
        )

        top_features = global_df.head(15)

        st.write("Top 15 features influencing model predictions.")

        st.bar_chart(
            top_features.set_index("feature")[
                "mean_absolute_shap"
            ]
        )

        st.dataframe(
            top_features,
            use_container_width=True
        )

        st.download_button(
            "Download Global SHAP Report",
            data=global_df.to_csv(index=False).encode("utf-8"),
            file_name="shap_global_importance.csv",
            mime="text/csv"
        )

    else:
        st.warning("Global SHAP report has unexpected columns.")

else:
    st.warning("Global SHAP report not found.")

# ------------------------------------------------------------
# 2. CLASS-WISE FEATURE IMPORTANCE
# ------------------------------------------------------------

st.divider()
st.subheader("2. Class-Wise Feature Importance")

if classwise_file.exists():

    classwise_df = pd.read_csv(classwise_file)

    required = {
        "traffic_class",
        "feature",
        "mean_absolute_shap"
    }

    if required.issubset(classwise_df.columns):

        available_classes = sorted(
            classwise_df["traffic_class"].dropna().unique()
        )

        selected_class = st.selectbox(
            "Select a traffic class",
            available_classes
        )

        selected_df = classwise_df[
            classwise_df["traffic_class"] == selected_class
        ].sort_values(
            "mean_absolute_shap",
            ascending=False
        ).head(15)

        st.write(
            f"Most influential features for: {selected_class}"
        )

        st.bar_chart(
            selected_df.set_index("feature")[
                "mean_absolute_shap"
            ]
        )

        st.dataframe(
            selected_df,
            use_container_width=True
        )

    else:
        st.warning("Class-wise SHAP report has unexpected columns.")

else:
    st.warning("Class-wise SHAP report not found.")

# ------------------------------------------------------------
# 3. INDIVIDUAL PREDICTION EXPLANATIONS
# ------------------------------------------------------------

st.divider()
st.subheader("3. Individual Prediction Explanations")

if summary_file.exists():

    individual_df = pd.read_csv(summary_file)

    st.write("Summary of individually explained predictions.")

    st.dataframe(
        individual_df,
        use_container_width=True
    )

    st.download_button(
        "Download Individual Prediction Summary",
        data=individual_df.to_csv(index=False).encode("utf-8"),
        file_name="individual_prediction_summary.csv",
        mime="text/csv"
    )

else:
    st.info("Individual prediction summary is not available.")

# ------------------------------------------------------------
# 4. INDIVIDUAL SHAP DETAIL FILES
# ------------------------------------------------------------

st.divider()
st.subheader("4. Explore Individual SHAP Reports")

individual_dir = XAI_DIR / "individual_predictions"

if individual_dir.exists():

    explanation_files = sorted(
        individual_dir.glob("prediction_*.csv")
    )

    if explanation_files:

        selected_file = st.selectbox(
            "Choose an individual prediction report",
            explanation_files,
            format_func=lambda path: path.name
        )

        explanation_df = pd.read_csv(selected_file)

        st.dataframe(
            explanation_df,
            use_container_width=True
        )

        st.download_button(
            "Download Selected Explanation",
            data=selected_file.read_bytes(),
            file_name=selected_file.name,
            mime="text/csv"
        )

    else:
        st.info("No individual SHAP report files found.")

else:
    st.info("Individual explanation folder not found.")

# ------------------------------------------------------------
# EXPLANATION LIMITATIONS
# ------------------------------------------------------------

st.divider()

st.caption(
    "SHAP importance describes model behavior, not causation. "
    "Mean absolute SHAP values show influence magnitude, "
    "not whether a feature increases or decreases a prediction. "
    "These explanations were generated using validation data; "
    "the held-out test split was not used."
)
