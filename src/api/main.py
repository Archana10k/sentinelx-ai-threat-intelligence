
from pathlib import Path
import io
import json

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


# ============================================================
# SENTINELX - FASTAPI MODEL SERVING
# Selected model: HistGradientBoostingClassifier
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = ROOT / "deployment" / "sentinelx_model.joblib"

SCHEMA_FILE = ROOT / "src" / "api" / "feature_schema.json"

MAX_RECORDS = 10000
CHUNK_SIZE = 2000


app = FastAPI(
    title="SentinelX AI Threat Intelligence API",
    description=(
        "Network traffic classification API powered by the "
        "selected HistGradientBoostingClassifier model."
    ),
    version="2.0.0",
)


# ------------------------------------------------------------
# Model artifacts
# ------------------------------------------------------------

model = None
feature_columns = []
class_names = []



def load_artifacts():
    """Load the trained model and establish its exact feature order."""

    global model, feature_columns, class_names

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    if not SCHEMA_FILE.exists():
        raise FileNotFoundError(
            f"Feature schema not found: {SCHEMA_FILE}"
        )

    loaded_model = joblib.load(MODEL_FILE)

    with SCHEMA_FILE.open("r", encoding="utf-8") as file:
        schema = json.load(file)

    loaded_features = schema.get("features")
    schema_feature_count = schema.get("feature_count")

    if not isinstance(loaded_features, list):
        raise ValueError("Feature schema must contain a feature list.")

    if not all(
        isinstance(feature, str) and feature.strip()
        for feature in loaded_features
    ):
        raise ValueError("Feature schema contains invalid feature names.")

    if len(loaded_features) != schema_feature_count:
        raise ValueError(
            "Feature schema count does not match its feature list."
        )

    expected_features = getattr(loaded_model, "n_features_in_", None)

    if expected_features is None:
        raise ValueError(
            "The loaded model does not expose n_features_in_."
        )

    if len(loaded_features) != expected_features:
        raise ValueError(
            f"Feature mismatch: schema has {len(loaded_features)} "
            f"features, but model expects {expected_features}."
        )

    if len(set(loaded_features)) != len(loaded_features):
        raise ValueError("Feature schema contains duplicate feature names.")

    loaded_classes = list(loaded_model.classes_)

    if not loaded_classes:
        raise ValueError("The loaded model has no class labels.")

    model = loaded_model
    feature_columns = loaded_features
    class_names = loaded_classes



try:
    load_artifacts()
    print("SentinelX HistGradientBoosting model loaded successfully.")
except Exception as exc:
    print(f"SentinelX model loading failed: {exc}")


# ------------------------------------------------------------
# Request schema
# ------------------------------------------------------------

class TrafficRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description=(
            "Dictionary containing all 78 required network traffic features."
        )
    )


# ------------------------------------------------------------
# Shared preprocessing and prediction helpers
# ------------------------------------------------------------

def prepare_features(dataframe: pd.DataFrame) -> np.ndarray:
    """Convert feature columns to the numeric format used by the model."""

    values = dataframe[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    values = values.replace([np.inf, -np.inf], np.nan)

    return values.to_numpy(dtype=np.float32)


def get_predictions(values: np.ndarray):
    """Return predicted classes and their model scores."""

    if model is None:
        raise RuntimeError("The trained model is not available.")

    scores = model.predict_proba(values)
    predicted_indices = np.argmax(scores, axis=1)

    predictions = [
        class_names[int(index)]
        for index in predicted_indices
    ]

    confidence_scores = scores[
        np.arange(len(predicted_indices)),
        predicted_indices
    ]

    return predictions, confidence_scores, scores


def get_category(label: str) -> str:
    return (
        "BENIGN"
        if str(label).strip().upper() == "BENIGN"
        else "MALICIOUS"
    )


# ------------------------------------------------------------
# Root and health endpoints
# ------------------------------------------------------------

@app.get("/")
def root():
    return {
        "application": "SentinelX AI Threat Intelligence",
        "message": "API is running.",
        "model": "HistGradientBoostingClassifier",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "model_name": "HistGradientBoostingClassifier",
        "feature_count": len(feature_columns),
        "class_count": len(class_names)
    }


# ------------------------------------------------------------
# Single-record prediction endpoint
# ------------------------------------------------------------

@app.post("/predict")
def predict(request: TrafficRequest):

    if model is None:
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
            raise ValueError(
                "All feature values must be finite numbers."
            )

        dataframe = pd.DataFrame(
            raw_values,
            columns=feature_columns
        )

        prepared = prepare_features(dataframe)

        predictions, confidence_scores, scores = get_predictions(prepared)

        predicted_class = predictions[0]
        predicted_index = int(np.argmax(scores[0]))

        ranked_indices = np.argsort(scores[0])[::-1][:5]

        top_predictions = [
            {
                "class": class_names[int(index)],
                "model_score": round(float(scores[0][index]), 6)
            }
            for index in ranked_indices
        ]

        return {
            "predicted_class": predicted_class,
            "traffic_category": get_category(predicted_class),
            "model_score": round(
                float(confidence_scores[0]), 6
            ),
            "top_predictions": top_predictions,
            "score_note": (
                "Model scores are not calibrated probabilities "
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
# CSV batch prediction endpoint
# ------------------------------------------------------------

@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):

    if model is None:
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
        for chunk in pd.read_csv(file.file, chunksize=CHUNK_SIZE):

            if total_records + len(chunk) > MAX_RECORDS:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Maximum upload size is {MAX_RECORDS:,} "
                        "records per request."
                    )
                )

            missing = [
                column for column in feature_columns
                if column not in chunk.columns
            ]

            if missing:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": (
                            "CSV is missing required model features."
                        ),
                        "missing_features": missing
                    }
                )

            prepared = prepare_features(chunk)

            predictions, confidence_scores, _ = get_predictions(prepared)

            categories = [
                get_category(label)
                for label in predictions
            ]

            result = pd.DataFrame({
                "record_number": range(
                    total_records + 1,
                    total_records + len(chunk) + 1
                ),
                "predicted_class": predictions,
                "traffic_category": categories,
                "model_score": np.round(confidence_scores, 6)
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

        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": (
                    "attachment; filename=sentinelx_predictions.csv"
                ),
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
