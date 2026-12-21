
import io

import numpy as np
import pandas as pd
import pytest
import torch

from fastapi.testclient import TestClient
from src.api import main as api


class IdentityTransformer:
    """Test transformer that leaves values unchanged."""

    def transform(self, values):
        return np.asarray(values, dtype=np.float32)


class FakeModel(torch.nn.Module):
    """Small deterministic model for API testing."""

    def forward(self, x):
        logits = torch.tensor(
            [2.0, 0.0],
            dtype=torch.float32,
            device=x.device
        )
        return logits.repeat(x.shape[0], 1)


@pytest.fixture
def client(monkeypatch):
    """Provide an isolated API test environment."""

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

    monkeypatch.setattr(
        api,
        "preprocessing",
        {
            "imputer": IdentityTransformer(),
            "scaler": IdentityTransformer()
        }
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
    assert "top_predictions" in data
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

    predictions = pd.read_csv(io.StringIO(response.text))

    assert len(predictions) == 3
    assert "predicted_class" in predictions.columns
    assert "traffic_category" in predictions.columns
    assert "model_score" in predictions.columns


def test_csv_missing_features_returns_422(client):
    csv_content = (
        "feature_1\n"
        "10\n"
        "20\n"
    )

    response = client.post(
        "/predict-csv",
        files={
            "file": (
                "invalid.csv",
                csv_content,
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
