import os
from fastapi.testclient import TestClient
from src.app.main import app

class FakePumpModel:
    def predict_proba(self, df):
        # Trigger high failure probability if vibration > 3.8
        vibration = df["vibration_mm_s"].iloc[0]
        if vibration > 3.8:
            return [[0.12, 0.88]]
        return [[0.95, 0.05]]

os.environ["API_KEY"] = "test-secret-key"
app.state.model = FakePumpModel()
app.state.metrics = {"total_predictions": 0, "failure_alerts": 0}

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}

def test_predict_normal_pump():
    headers = {"X-API-Key": "test-secret-key"}
    payload = {
        "pressure_psi": 150.0,
        "temperature_f": 175.0,
        "flow_rate_gpm": 500.0,
        "vibration_mm_s": 2.1,
    }
    response = client.post("/predict", json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json() == {"status": "Normal", "failure_probability": 0.05}

def test_predict_failure_risk_and_metrics():
    headers = {"X-API-Key": "test-secret-key"}
    payload = {
        "pressure_psi": 110.0,
        "temperature_f": 205.0,
        "flow_rate_gpm": 400.0,
        "vibration_mm_s": 4.5,
    }
    response = client.post("/predict", json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json() == {"status": "Failure Risk", "failure_probability": 0.88}

    # Verify /metrics tracked both predictions (1 normal + 1 alert)
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["total_predictions"] == 2
    assert metrics_resp.json()["failure_alerts"] == 1
