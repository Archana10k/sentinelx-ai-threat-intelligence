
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
