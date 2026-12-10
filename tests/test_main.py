import os
from fastapi.testclient import TestClient
from src.app.main import app


# 1. Create a tiny 3-line fake model so tests pass without Google Cloud
class FakeModel:
    def predict(self, features):
        # Returns the sum of the two features as a dummy prediction
        return [features[0][0] + features[0][1]]


# 2. Configure test environment
os.environ["API_KEY"] = "test-secret-key"
app.state.model = FakeModel()

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_single_predict():
    headers = {"X-API-Key": "test-secret-key"}
    payload = {"feature_1": 10.0, "feature_2": 5.5}

    response = client.post("/predict", json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json() == {"prediction": 15.5}


def test_batch_predict():
    headers = {"X-API-Key": "test-secret-key"}
    payload = {
        "items": [
            {"feature_1": 1.0, "feature_2": 2.0},
            {"feature_1": 3.0, "feature_2": 4.0},
        ]
    }

    response = client.post("/predict/batch", json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json() == {
        "predictions": [
            {"prediction": 3.0},
            {"prediction": 7.0},
        ]
    }


def test_invalid_api_key():
    headers = {"X-API-Key": "wrong-key"}
    payload = {"feature_1": 10.0, "feature_2": 5.5}

    response = client.post("/predict", json=payload, headers=headers)
    assert response.status_code == 401
