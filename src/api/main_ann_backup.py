
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
import io
from pydantic import BaseModel, Field


# ============================================================
# SENTINELX - FASTAPI MODEL SERVING
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    ROOT / "data" / "models" / "deep_learning" / "sentinelx_ann.pth"
)

PREPROCESS_FILE = (
    ROOT / "data" / "models" / "deep_learning" / "ann_preprocessing.joblib"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

            nn.Linear(64, output_size),
        )

    def forward(self, x):
        return self.network(x)


app = FastAPI(
    title="SentinelX AI Threat Intelligence API",
    description=(
        "Network traffic classification API powered by a trained "
        "PyTorch Artificial Neural Network."
    ),
    version="1.0.0",
)


# ------------------------------------------------------------
# Load model and preprocessing artifacts
# ------------------------------------------------------------

model = None
preprocessing = None
feature_columns = []
class_names = []


def load_artifacts():
    global model, preprocessing, feature_columns, class_names

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    if not PREPROCESS_FILE.exists():
        raise FileNotFoundError(
            f"Preprocessing file not found: {PREPROCESS_FILE}"
        )

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=False
    )

    preprocessing = joblib.load(PREPROCESS_FILE)

    feature_columns = preprocessing["feature_columns"]
    class_names = list(preprocessing["label_encoder"].classes_)

    model = TrafficANN(
        checkpoint["input_size"],
        checkpoint["output_size"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    if len(feature_columns) != checkpoint["input_size"]:
        raise ValueError(
            "Feature count does not match the trained model."
        )

    if class_names != list(checkpoint["class_names"]):
        raise ValueError(
            "Class names do not match the trained model."
        )


try:
    load_artifacts()
    print("SentinelX model loaded successfully.")
except Exception as exc:
    print(f"SentinelX model loading failed: {exc}")


# ------------------------------------------------------------
# Request schema
# ------------------------------------------------------------

class TrafficRequest(BaseModel):
    features: Dict[str, float] = Field(
        ...,
        description="Dictionary containing every required network traffic feature."
    )


# ------------------------------------------------------------
# Health endpoint
# ------------------------------------------------------------

@app.get("/")
def root():
    return {
        "application": "SentinelX AI Threat Intelligence",
        "message": "API is running.",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "feature_count": len(feature_columns),
        "class_count": len(class_names)
    }


# ------------------------------------------------------------
# Prediction endpoint
# ------------------------------------------------------------

@app.post("/predict")
def predict(request: TrafficRequest):

    if model is None or preprocessing is None:
        raise HTTPException(
            status_code=503,
            detail="The trained model is not available."
        )

    supplied = request.features

    missing = [
        feature for feature in feature_columns
        if feature not in supplied
    ]

    extra = [
        feature for feature in supplied
        if feature not in feature_columns
    ]

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Input feature names do not match the model.",
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    try:
        raw_values = np.array(
            [[float(supplied[name]) for name in feature_columns]],
            dtype=np.float32
        )

        if not np.isfinite(raw_values).all():
            raise ValueError("All feature values must be finite numbers.")

        imputer = preprocessing["imputer"]
        scaler = preprocessing["scaler"]

        processed = imputer.transform(raw_values)
        processed = scaler.transform(processed).astype(np.float32)

        input_tensor = torch.from_numpy(processed).to(DEVICE)

        with torch.no_grad():
            logits = model(input_tensor)
            scores = torch.softmax(logits, dim=1)[0].cpu().numpy()

        predicted_index = int(np.argmax(scores))
        predicted_class = class_names[predicted_index]

        category = (
            "BENIGN"
            if predicted_class.strip().upper() == "BENIGN"
            else "MALICIOUS"
        )

        ranked = np.argsort(scores)[::-1][:5]

        top_predictions = [
            {
                "class": class_names[int(index)],
                "model_score": round(float(scores[index]), 6)
            }
            for index in ranked
        ]

        return {
            "predicted_class": predicted_class,
            "traffic_category": category,
            "model_score": round(float(scores[predicted_index]), 6),
            "top_predictions": top_predictions,
            "score_note": (
                "Softmax model scores are not calibrated probabilities "
                "and should not be interpreted as certainty."
            )
        }

    except HTTPException:
        raise

    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid feature values: {str(exc)}"
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        )

# ------------------------------------------------------------
# CSV BATCH PREDICTION ENDPOINT
# ------------------------------------------------------------

@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):

    if model is None or preprocessing is None:
        raise HTTPException(
            status_code=503,
            detail="The trained model is not available."
        )

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    output = io.StringIO()
    total_records = 0
    class_counts = {}

    try:
        # Process the uploaded file in small chunks.
        for chunk in pd.read_csv(file.file, chunksize=2000):

            if total_records + len(chunk) > 10000:
                raise HTTPException(
                    status_code=413,
                    detail="Maximum upload size is 10,000 records per request."
                )

            missing = [
                col for col in feature_columns
                if col not in chunk.columns
            ]

            if missing:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": "CSV is missing required model features.",
                        "missing_features": missing
                    }
                )

            X = chunk[feature_columns].apply(
                pd.to_numeric, errors="coerce"
            )

            X = X.replace([np.inf, -np.inf], np.nan)

            X_processed = preprocessing["imputer"].transform(
                X.to_numpy(dtype=np.float32)
            )

            X_processed = preprocessing["scaler"].transform(
                X_processed
            ).astype(np.float32)

            predictions = []
            scores = []

            model.eval()

            with torch.no_grad():
                for start in range(0, len(X_processed), 2048):

                    batch = torch.from_numpy(
                        X_processed[start:start + 2048]
                    ).to(DEVICE)

                    logits = model(batch)
                    probabilities = torch.softmax(
                        logits, dim=1
                    )

                    batch_scores, batch_predictions = torch.max(
                        probabilities, dim=1
                    )

                    predictions.extend(
                        batch_predictions.cpu().numpy()
                    )

                    scores.extend(
                        batch_scores.cpu().numpy()
                    )

            predicted_labels = [
                class_names[int(index)]
                for index in predictions
            ]

            categories = [
                "BENIGN" if label.strip().upper() == "BENIGN"
                else "MALICIOUS"
                for label in predicted_labels
            ]

            result = pd.DataFrame({
                "record_number": range(
                    total_records + 1,
                    total_records + len(chunk) + 1
                ),
                "predicted_class": predicted_labels,
                "traffic_category": categories,
                "model_score": np.round(scores, 6)
            })

            for label, count in result["predicted_class"].value_counts().items():
                class_counts[label] = (
                    class_counts.get(label, 0) + int(count)
                )

            result.to_csv(
                output,
                index=False,
                header=(total_records == 0)
            )

            total_records += len(chunk)

        if total_records == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV contains no records."
            )

        output.seek(0)

        filename = "sentinelx_predictions.csv"

        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "X-Total-Records": str(total_records),
                "X-Predicted-Classes": str(len(class_counts))
            }
        )

    except HTTPException:
        raise

    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV is empty."
        )

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"CSV processing failed: {str(exc)}"
        )

    finally:
        await file.close()
