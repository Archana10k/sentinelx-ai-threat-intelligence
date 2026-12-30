# SentinelX - AI-Powered Network Threat Intelligence

An end-to-end machine learning cybersecurity platform designed to classify network traffic and identify potential malicious activity using supervised machine learning.

SentinelX combines network traffic analysis, model evaluation, explainable AI, a FastAPI prediction service, and an interactive Streamlit dashboard.

## Live Deployment

| Component | Public URL |
|---|---|
| Streamlit Dashboard | https://sentinelx-ai-threat-intelligence-56tbvgyjv9wq9ncwf82gkp.streamlit.app/ |
| FastAPI Backend | https://sentinelx-api-archana.onrender.com |
| API Documentation | https://sentinelx-api-archana.onrender.com/docs |
| API Health Check | https://sentinelx-api-archana.onrender.com/health |

**Try SentinelX:** Upload a cleaned network traffic CSV file to classify network traffic as BENIGN or MALICIOUS and explore model insights.

> Note: The public dashboard supports up to 10,000 records per upload. The free backend may take longer to respond after periods of inactivity.

## Key Features

- **Multi-class traffic classification:** Classifies network traffic into 15 classes, including BENIGN and multiple attack categories.
- **Machine learning experimentation:** Compares Decision Trees, Random Forests, Extra Trees, Gradient Boosting, HistGradientBoosting and a deep learning ANN.
- **Data quality auditing:** Performs missing-value analysis, duplicate detection, label-conflict checks and class-imbalance analysis.
- **Group-aware evaluation:** Uses group-aware dataset splits to reduce the risk of duplicate-related data leakage.
- **FastAPI backend:** Provides single-record and batch CSV prediction endpoints.
- **Streamlit dashboard:** Supports CSV uploads, traffic classification, result visualizations and downloadable prediction reports.
- **Explainable AI:** Uses SHAP to analyze global, class-wise and individual model feature contributions.
- **Automated testing:** Includes API endpoint tests using pytest.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Deep learning experiments | PyTorch |
| Explainable AI | SHAP |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Testing | Pytest |
| Model serialization | Joblib |
| Version control | Git, GitHub |

## Dataset

The project uses network traffic data from the CICIDS2017 dataset.

The consolidated dataset contains:

- 2,574,264 records
- 78 model input features
- 15 traffic classes
- Multiple source CSV files

Dataset preparation includes:

1. Combining source datasets.
2. Cleaning and validating records.
3. Inspecting missing values and duplicate records.
4. Auditing label conflicts.
5. Analyzing class imbalance.
6. Creating group-aware training, validation and test splits.

**Dataset note:** The original dataset is not included in this repository. Users must obtain the dataset separately and prepare the expected local data files.


### Reproducing the Dataset and Model Pipeline

The following steps describe how to prepare the dataset and reproduce the selected model workflow.

**Expected input:**

Place the eight CICIDS2017 source CSV files inside:

```text
data/raw/cicids2017/
```

**Step 1: Clean the source datasets**

```bash
python src/clean_all_datasets.py
```

This generates cleaned CSV files and a cleaning report in `data/processed/`.

**Step 2: Build the consolidated dataset**

```bash
python src/build_master_dataset.py
```

This combines the eight cleaned CSV files into:

```text
data/processed/master_dataset.csv
```

**Step 3: Generate group-aware data splits**

```bash
python src/create_group_aware_splits.py
```

This creates the split assignment file:

```text
data/group_aware/row_split_assignment.npy
```

The split assignments are:

- `0`: Training
- `1`: Validation
- `2`: Testing

Identical feature fingerprints are assigned to the same split to reduce duplicate-feature leakage across datasets.

**Step 4: Run class-weight experiments**

```bash
python src/optimize_class_weights.py
```

This evaluates class-weight strategies and generates candidate HistGradientBoosting models.

The selected API model is:

```text
data/models/class_weight_experiments/hist_gradient_uniform.joblib
```

**Important:** Dataset preparation and model experiments can require substantial processing time and memory. The dataset, generated split assignments, reports and trained model artifacts are not included in the GitHub repository.

The test split was not used to train or tune the selected model, but it was used to evaluate candidates during model selection. Therefore, it should not be described as a completely untouched final test set.

## Model Development

Multiple machine learning approaches were evaluated.

Experiments included:

- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting
- Artificial Neural Network
- Class-weight experiments
- Resampling experiments
- Hyperparameter optimization

The selected API model is a `HistGradientBoostingClassifier`, using the uniform candidate model.

The model uses 78 network traffic features to predict one of 15 classes.

## Model Evaluation

The selected model was evaluated on 387,362 records from the group-aware test split.

| Metric | Result |
|---|---:|
| Accuracy | 99.79% |
| Balanced Accuracy | 96.62% |
| Macro Precision | 84.26% |
| Macro Recall | 96.62% |
| Macro F1-score | 87.76% |
| Weighted F1-score | 99.80% |

### Attack Detection Summary

On the evaluated test split:

| Measure | Result |
|---|---:|
| Actual attack records | 63,843 |
| Attacks detected as malicious | 63,682 |
| Attacks classified as BENIGN | 161 |
| Attack detection recall | 99.75% |
| Actual benign records | 323,519 |
| Benign records incorrectly flagged | 485 |

These are results from the evaluated dataset, not a guarantee of real-world detection performance.

### Evaluation Transparency

The test split was not used to train or tune the selected model. However, it had previously been used to evaluate another candidate model.

Therefore, the test split was not completely untouched during the overall model-selection process.

Some attack classes have very small sample counts, so their individual performance metrics should be interpreted cautiously.

## System Architecture

The application follows this workflow:

1. Network traffic records are supplied as a CSV file or individual feature values.
2. The backend validates the input features.
3. The trained HistGradientBoosting model generates predictions.
4. Traffic is categorized as BENIGN or MALICIOUS.
5. Prediction results and model scores are returned.
6. The Streamlit dashboard displays the results and visualizations.

## Project Structure

```text
sentinelx-ai-threat-intelligence/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── models/
│   └── group_aware/
│
├── models/
│
├── reports/
│   ├── data_quality/
│   ├── eda/
│   ├── models/
│   ├── optimization/
│   ├── final_evaluation/
│   ├── uniform_candidate_test/
│   ├── error_analysis/
│   ├── validation/
│   └── xai/
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── dashboard/
│   │   └── app.py
│   │
│   ├── build_master_dataset.py
│   ├── preprocess_dataset.py
│   ├── train_tree_models.py
│   ├── train_boosting_models.py
│   ├── train_deep_learning.py
│   ├── evaluate_final_model.py
│   ├── evaluate_uniform_candidate.py
│   └── explainable_ai.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
├── requirements-dev.txt
├── requirements-research.txt
├── environment_test.py
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Archana10k/sentinelx-ai-threat-intelligence.git
cd sentinelx-ai-threat-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Choose the dependency file based on your intended use.

**Core application dependencies (API and dashboard):**

```bash
python -m pip install -r requirements.txt
```

**Development and testing dependencies:**

```bash
python -m pip install -r requirements-dev.txt
```

This includes the core application dependencies and testing tools such as pytest and httpx.

**Research and explainability dependencies:**

```bash
python -m pip install -r requirements-research.txt
```

This includes the core application dependencies and research libraries such as SHAP, Matplotlib, Seaborn and PyTorch.

### 4. Prepare the required local artifacts

The repository excludes large datasets and trained model artifacts.

Before starting the application, prepare the required files locally:

- Processed dataset at the path configured by `DATA_FILE` in `src/api/main.py`.
- Selected trained model at the path configured by `MODEL_FILE` in `src/api/main.py`.

The selected model is:

```text
data/models/class_weight_experiments/hist_gradient_uniform.joblib
```

The model and dataset must have compatible feature definitions and feature ordering.

## Running the Application

### 1. Start the FastAPI backend

In the first terminal:

```powershell
uvicorn src.api.main:app --reload
```

API address:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

### 2. Start the Streamlit dashboard

In a second terminal:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/dashboard/app.py
```

Open the dashboard:

```text
http://localhost:8501
```

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model and API health |
| POST | `/predict` | Single-record prediction |
| POST | `/predict-csv` | Batch CSV prediction |

The CSV endpoint supports up to 10,000 records per request.

The prediction response includes the predicted class, traffic category and model score.

**Note:** Model scores are not calibrated probabilities and should not be interpreted as certainty.

## Explainable AI

SentinelX integrates SHAP-based explainability to investigate model behavior.

The explainability reports include:

- Global feature importance.
- Class-wise feature importance.
- Individual prediction explanations.
- Feature contribution visualizations.

The dashboard provides access to these reports to help understand which network features influence model outputs.

**Important:** The existing SHAP reports are based on validation data. They are not automatically generated explanations for each newly uploaded prediction. SHAP feature contributions indicate model behavior, not causation.


## Testing

SentinelX includes an automated API test suite built with Pytest and FastAPI TestClient.

### Install development dependencies

```powershell
python -m pip install -r requirements-dev.txt
```

### Run the API test suite

```powershell
python -m pytest tests/test_api.py -v
```

### Test Coverage

The API test suite covers 10 test cases:

1. Root endpoint response.
2. API health endpoint and model status.
3. Valid single-record prediction.
4. Missing features in prediction requests.
5. Unexpected extra features in prediction requests.
6. Non-finite input value validation.
7. CSV batch prediction.
8. CSV files with missing required features.
9. Invalid non-CSV file uploads.
10. Empty CSV file validation.

### Previous Test Results

The test suite previously completed successfully:

- **10 tests passed**
- No test failures.

These tests validate API endpoint behavior, input validation and CSV prediction handling.
