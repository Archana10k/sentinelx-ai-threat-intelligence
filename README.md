# SentinelX - AI-Powered Network Threat Intelligence

An end-to-end machine learning cybersecurity platform designed to classify network traffic and identify potential malicious activity using supervised machine learning.

SentinelX combines network traffic analysis, model evaluation, explainable AI, a FastAPI prediction service, and an interactive Streamlit dashboard.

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
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â”œâ”€â”€ processed/
â”‚   â”œâ”€â”€ models/
â”‚   â””â”€â”€ group_aware/
â”‚
â”œâ”€â”€ models/
â”‚
â”œâ”€â”€ reports/
â”‚   â”œâ”€â”€ data_quality/
â”‚   â”œâ”€â”€ eda/
â”‚   â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ optimization/
â”‚   â”œâ”€â”€ final_evaluation/
â”‚   â”œâ”€â”€ uniform_candidate_test/
â”‚   â”œâ”€â”€ error_analysis/
â”‚   â”œâ”€â”€ validation/
â”‚   â””â”€â”€ xai/
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ api/
â”‚   â”‚   â””â”€â”€ main.py
â”‚   â”‚
â”‚   â”œâ”€â”€ dashboard/
â”‚   â”‚   â””â”€â”€ app.py
â”‚   â”‚
â”‚   â”œâ”€â”€ build_master_dataset.py
â”‚   â”œâ”€â”€ preprocess_dataset.py
â”‚   â”œâ”€â”€ train_tree_models.py
â”‚   â”œâ”€â”€ train_boosting_models.py
â”‚   â”œâ”€â”€ train_deep_learning.py
â”‚   â”œâ”€â”€ evaluate_final_model.py
â”‚   â”œâ”€â”€ evaluate_uniform_candidate.py
â”‚   â””â”€â”€ explainable_ai.py
â”‚
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_api.py
â”‚
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ environment_test.py
â”œâ”€â”€ .gitignore
â””â”€â”€ README.md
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

```bash
pip install -r requirements.txt
```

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

Run the API test suite using:

```powershell
python -m pytest tests/test_api.py -v
```

The existing API test suite covers:

- Root endpoint.
- Health endpoint.
- Single prediction.
- Missing and unexpected features.
- Invalid numeric values.
- CSV batch predictions.
- Missing CSV features.
- Invalid upload formats.
- Empty CSV uploads.

## Limitations and Future Improvements

Current limitations:

- Performance on rare attack classes requires further investigation because some classes have very few evaluation samples.
- The selected test split was previously used to compare another model candidate.
- Model scores are not calibrated probabilities.
- Existing SHAP reports are based on validation data rather than every uploaded prediction.
- The current application uses local model and dataset artifacts.

Potential future improvements:

- Evaluate on additional independent network traffic datasets.
- Improve rare-class detection.
- Add calibrated prediction scores.
- Generate on-demand explanations for uploaded traffic.
- Introduce real-time network traffic ingestion.
- Add monitoring and model-drift detection.
- Improve deployment and scalability.

## Author

**Archana Kumari**

- GitHub: https://github.com/Archana10k
- LinkedIn: https://www.linkedin.com/in/archana-kumari-b82711307

---

*SentinelX is an educational and portfolio-oriented cybersecurity machine learning project. Its predictions should not be treated as a substitute for a production-grade security monitoring system.*
