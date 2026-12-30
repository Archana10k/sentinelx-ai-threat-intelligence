import io
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# ============================================================
# SENTINELX - AI THREAT INTELLIGENCE DASHBOARD
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

# API configuration:
# 1. Environment variable (preferred)
# 2. Streamlit Cloud secret
# 3. Local development default

API_BASE_URL = os.getenv("SENTINELX_API_URL", "").strip()

if not API_BASE_URL:
    try:
        API_BASE_URL = st.secrets["SENTINELX_API_URL"]
    except Exception:
        API_BASE_URL = "http://127.0.0.1:8000"

API_BASE_URL = API_BASE_URL.rstrip("/")

API_URL = f"{API_BASE_URL}/predict-csv"
HEALTH_URL = f"{API_BASE_URL}/health"

MAX_RECORDS = 10000
XAI_DIR = ROOT / "reports" / "xai"


st.set_page_config(
    page_title="SentinelX | Threat Intelligence",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# HEADER
# ============================================================

st.title("🛡️ SentinelX")
st.subheader("AI-Powered Network Threat Intelligence")

st.caption(
    "Machine-learning-based network traffic classification "
    "and explainable AI."
)


# ============================================================
# BACKEND HEALTH AND MODEL INFORMATION
# ============================================================

st.sidebar.title("System Information")

health_data = None
api_online = False

st.sidebar.subheader("Backend Status")

try:
    health_response = requests.get(
        HEALTH_URL,
        timeout=5
    )

    if health_response.status_code == 200:
        health_data = health_response.json()
        api_online = health_data.get("model_loaded", False)

        if api_online:
            st.sidebar.success("Model online")
        else:
            st.sidebar.error("Model not loaded")

    else:
        st.sidebar.error(
            f"API returned status {health_response.status_code}"
        )

except requests.RequestException:
    st.sidebar.error(
        "API unavailable. Start the FastAPI backend first."
    )


if health_data:
    st.sidebar.write(
        f"**Model:** {health_data.get('model_name', 'Unknown')}"
    )

    st.sidebar.write(
        f"**Backend:** FastAPI"
    )

    st.sidebar.write(
        f"**Classes:** {health_data.get('class_count', 'Unknown')}"
    )

    st.sidebar.write(
        f"**Features:** {health_data.get('feature_count', 'Unknown')}"
    )

else:
    st.sidebar.write("**Model:** Not connected")
    st.sidebar.write("**Backend:** FastAPI")


st.sidebar.info(
    f"Maximum records per upload: {MAX_RECORDS:,}"
)


# ============================================================
# DATASET UPLOAD
# ============================================================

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

        st.subheader("Dataset Preview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Uploaded Records",
            f"{len(original_df):,}"
        )

        col2.metric(
            "Total Columns",
            f"{len(original_df.columns):,}"
        )

        col3.metric(
            "Required Features",
            health_data.get("feature_count", 78)
            if health_data else 78
        )

        st.write(f"**File:** {uploaded_file.name}")

        st.dataframe(
            original_df.head(10),
            width="stretch"
        )

        if len(original_df) == 0:
            st.error("The uploaded CSV is empty.")

        elif len(original_df) > MAX_RECORDS:
            st.error(
                f"This version supports up to {MAX_RECORDS:,} "
                "records per upload. Please upload a smaller CSV."
            )

        elif not api_online:
            st.warning(
                "The prediction API is unavailable. "
                "Start the FastAPI backend before analyzing traffic."
            )

        else:

            if st.button(
                "Analyze Network Traffic",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing network traffic using SentinelX HGB..."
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
                                    columns=["record_number"],
                                    errors="ignore"
                                ).reset_index(drop=True)
                            ],
                            axis=1
                        )

                        st.session_state["sentinelx_results"] = results

                        st.success(
                            "Network traffic analysis completed successfully!"
                        )

                    except requests.RequestException as error:
                        st.error(
                            f"Could not connect to SentinelX API: {error}"
                        )

    except Exception as error:
        st.error(
            f"Could not read the uploaded CSV: {error}"
        )


# ============================================================
# PREDICTION RESULTS
# ============================================================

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

    benign_percentage = (
        benign / total * 100 if total else 0
    )

    malicious_percentage = (
        malicious / total * 100 if total else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{total:,}"
    )

    col2.metric(
        "Benign Traffic",
        f"{benign:,}",
        f"{benign_percentage:.2f}%"
    )

    col3.metric(
        "Malicious Traffic",
        f"{malicious:,}",
        f"{malicious_percentage:.2f}%"
    )

    # Traffic category distribution

    st.subheader("Traffic Category Distribution")

    category_counts = (
        results["traffic_category"]
        .value_counts()
        .rename_axis("Category")
        .to_frame("Records")
    )

    st.bar_chart(category_counts)

    # Attack class distribution

    st.subheader("Attack Class Distribution")

    class_counts = (
        results["predicted_class"]
        .value_counts()
        .rename_axis("Predicted Class")
        .to_frame("Records")
    )

    st.bar_chart(class_counts)

    # Prediction table

    st.subheader("Prediction Results")

    display_columns = [
        "predicted_class",
        "traffic_category",
        "model_score"
    ]

    st.dataframe(
        results[display_columns].head(100),
        width="stretch"
    )

    st.caption(
        "Model scores are HGB classifier output scores. "
        "They are not calibrated probabilities and should not "
        "be interpreted as certainty."
    )

    # Download complete report

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Complete Prediction Report",
        data=csv_data,
        file_name="sentinelx_threat_report.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# EXPLAINABLE AI - SHAP INTEGRATION
# ============================================================

st.divider()

st.header("🧠 Explainable AI - Model Insights")

st.write(
    "Explore how network traffic features influence "
    "the selected HistGradientBoosting model."
)

st.info(
    "The SHAP reports below describe the HGB model's "
    "validation-data explanations. They are global and "
    "individual analysis reports, not explanations generated "
    "automatically for each newly uploaded record."
)


global_file = XAI_DIR / "shap_global_importance.csv"

classwise_file = (
    XAI_DIR / "shap_classwise_importance.csv"
)

summary_file = (
    XAI_DIR / "individual_prediction_summary.csv"
)


# ============================================================
# 1. GLOBAL FEATURE IMPORTANCE
# ============================================================

st.subheader("1. Global Feature Importance")

if global_file.exists():

    try:
        global_df = pd.read_csv(global_file)

        required_columns = {
            "feature",
            "mean_absolute_shap"
        }

        if required_columns.issubset(global_df.columns):

            global_df = global_df.sort_values(
                "mean_absolute_shap",
                ascending=False
            )

            top_features = global_df.head(15)

            st.write(
                "Top 15 features influencing HGB model predictions."
            )

            st.bar_chart(
                top_features.set_index("feature")[
                    "mean_absolute_shap"
                ]
            )

            st.dataframe(
                top_features,
                width="stretch"
            )

            st.download_button(
                "Download Global SHAP Report",
                data=global_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="shap_global_importance.csv",
                mime="text/csv"
            )

        else:
            st.warning(
                "Global SHAP report has unexpected columns."
            )

    except Exception as error:
        st.error(
            f"Could not load global SHAP report: {error}"
        )

else:
    st.warning(
        "Global SHAP report not found."
    )


# ============================================================
# 2. CLASS-WISE FEATURE IMPORTANCE
# ============================================================

st.divider()

st.subheader("2. Class-Wise Feature Importance")

if classwise_file.exists():

    try:
        classwise_df = pd.read_csv(classwise_file)

        required_columns = {
            "traffic_class",
            "feature",
            "mean_absolute_shap"
        }

        if required_columns.issubset(classwise_df.columns):

            available_classes = sorted(
                classwise_df["traffic_class"]
                .dropna()
                .unique()
            )

            if available_classes:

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
                    width="stretch"
                )

            else:
                st.info(
                    "No class-wise SHAP records are available."
                )

        else:
            st.warning(
                "Class-wise SHAP report has unexpected columns."
            )

    except Exception as error:
        st.error(
            f"Could not load class-wise SHAP report: {error}"
        )

else:
    st.warning(
        "Class-wise SHAP report not found."
    )


# ============================================================
# 3. INDIVIDUAL PREDICTION SUMMARY
# ============================================================

st.divider()

st.subheader("3. Individual Prediction Explanations")

if summary_file.exists():

    try:
        individual_df = pd.read_csv(summary_file)

        st.write(
            "Summary of individually explained validation predictions."
        )

        st.dataframe(
            individual_df,
            width="stretch"
        )

        st.download_button(
            "Download Individual Prediction Summary",
            data=individual_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="individual_prediction_summary.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(
            f"Could not load individual prediction summary: {error}"
        )

else:
    st.info(
        "Individual prediction summary is not available."
    )


# ============================================================
# 4. INDIVIDUAL SHAP DETAIL FILES
# ============================================================

st.divider()

st.subheader("4. Explore Individual SHAP Reports")

individual_dir = (
    XAI_DIR / "individual_predictions"
)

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

        try:
            explanation_df = pd.read_csv(
                selected_file
            )

            st.dataframe(
                explanation_df,
                width="stretch"
            )

            st.download_button(
                "Download Selected Explanation",
                data=selected_file.read_bytes(),
                file_name=selected_file.name,
                mime="text/csv"
            )

        except Exception as error:
            st.error(
                f"Could not read selected explanation: {error}"
            )

    else:
        st.info(
            "No individual SHAP report files found."
        )

else:
    st.info(
        "Individual explanation folder not found."
    )


# ============================================================
# EXPLANATION LIMITATIONS
# ============================================================

st.divider()

st.caption(
    "SHAP feature importance describes model behavior, not causation. "
    "Mean absolute SHAP values indicate influence magnitude, "
    "not whether a feature increases or decreases a prediction. "
    "These explanations were generated using validation data; "
    "the held-out test split was not used."
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "SentinelX | AI/ML Network Threat Intelligence Project"
)
