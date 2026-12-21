
import io

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient
from src.api import main as api


class FakeModel:
    """Simple fake classifier for testing API endpoints."""

    classes_ = np.array(["BENIGN", "Bot"])

    def predict(self, values):
        return np.array(["BENIGN"] * len(values))

    def predict_proba(self, values):
        return np.tile(
            np.array([[0.8, 0.2]], dtype=float),
            (len(values), 1)
        )


@pytest.fixture
def client(monkeypatch):
    """Create an isolated test API with a fake classifier."""

    monkeypatch.setattr(
        api,
        "feature_columns",
        ["feature_1", "feature_2"]
    )

    monkeypatch.setattr(
        api,
        "class_names",
        ["BENIGN", "Bot"]
    )

    monkeypatch.setattr(
        api,
        "model",
        FakeModel()
    )

    return TestClient(api.app)


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == (
        "SentinelX AI Threat Intelligence"
    )


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["feature_count"] == 2
    assert data["class_count"] == 2


def test_valid_single_prediction(client):
    response = client.post(
        "/predict",
        json={
            "features": {
                "feature_1": 10.0,
                "feature_2": 20.0
            }
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_class"] == "BENIGN"
    assert data["traffic_category"] == "BENIGN"
    assert len(data["top_predictions"]) == 2


def test_missing_feature_returns_422(client):
    response = client.post(
        "/predict",
        json={
            "features": {
                "feature_1": 10.0
            }
        }
    )

    assert response.status_code == 422


def test_extra_feature_returns_422(client):
    response = client.post(
        "/predict",
        json={
            "features": {
                "feature_1": 10.0,
                "feature_2": 20.0,
                "unexpected_feature": 30.0
            }
        }
    )

    assert response.status_code == 422


def test_non_finite_value_returns_422(client):
    response = client.post(
        "/predict",
        content=(
            '{"features": {'
            '"feature_1": NaN,'
            '"feature_2": 20.0'
            '}}'
        ),
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_csv_batch_prediction(client):
    csv_content = (
        "feature_1,feature_2\n"
        "10,20\n"
        "30,40\n"
        "50,60\n"
    )

    response = client.post(
        "/predict-csv",
        files={
            "file": (
                "traffic.csv",
                csv_content,
                "text/csv"
            )
        }
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["x-total-records"] == "3"

    predictions = pd.read_csv(
        io.StringIO(response.text)
    )

    assert len(predictions) == 3
    assert "predicted_class" in predictions.columns
    assert "traffic_category" in predictions.columns
    assert "model_score" in predictions.columns


def test_csv_missing_features_returns_422(client):
    response = client.post(
        "/predict-csv",
        files={
            "file": (
                "invalid.csv",
                "feature_1\n10\n20\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 422


def test_non_csv_upload_returns_400(client):
    response = client.post(
        "/predict-csv",
        files={
            "file": (
                "traffic.txt",
                "sample data",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_empty_csv_returns_400(client):
    response = client.post(
        "/predict-csv",
        files={
            "file": (
                "empty.csv",
                "",
                "text/csv"
            )
        }
    )

    assert response.status_code == 400
