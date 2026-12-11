# Centrifugal Pump Failure Prediction API (FastAPI + GCS + Cloud Run)

A containerized, low-latency machine learning inference microservice built with **FastAPI**, **Pydantic**, and **Scikit-learn**. It predicts centrifugal pump failure risk from real-time process sensor readings (`pressure_psi`, `temperature_f`, `flow_rate_gpm`, `vibration_mm_s`) while decoupling model storage (**Google Cloud Storage**) from stateless serverless compute (**Google Cloud Run**).
## Live Deployment (Google Cloud Run)
* **Interactive API Docs (Swagger UI):** https://run.app
* **Health Check:** https://run.app
* **Demo API Key:** `demo-pump-key` (click **Authorize** in Swagger UI to test `/predict`)

## System Architecture

```mermaid
flowchart LR
    Sensor[Process Sensor / Client] -->|HTTPS + X-API-Key| CloudRun[Google Cloud Run<br/>FastAPI + Uvicorn]
    subgraph Container [Docker Container]
        CloudRun --> Validation[Pydantic Sensor Bounds<br/>Validation]
        Validation --> Predictor[Random Forest<br/>Failure Predictor]
        Predictor --> Metrics[Live /metrics<br/>Alert Tracking]
    end
    GCS[(Google Cloud Storage<br/>model.joblib)] -.->|Loaded via Lifespan<br/>on Startup| Predictor
    Predictor -->|Risk Status & Probability| Sensor
```

## Key Engineering Decisions
* **Domain-Grounded Physical Constraints:** Pydantic schemas enforce physical sensor bounds (`pressure_psi > 0`, `flow_rate_gpm >= 0`, `vibration_mm_s >= 0`) to prevent invalid SCADA/sensor payloads from reaching the model.
* **Decoupled Model Storage:** Model artifacts (`.joblib`) are stored in GCS and loaded into memory once during FastAPI `lifespan` startup, allowing model retraining without rebuilding the Docker container.
* **Post-Deployment Monitoring (`/metrics`):** Tracks total inference requests, failure alert counts, and real-time alert rates to detect anomalous equipment behavior or sudden prediction drift.
* **Automated CI/CD & Security:** Protected via `X-API-Key` header authentication and backed by GitHub Actions running `pytest` on every push.

## Example API Request
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-local-dev-key" \
  -d '{
    "pressure_psi": 110.0,
    "temperature_f": 205.0,
    "flow_rate_gpm": 400.0,
    "vibration_mm_s": 4.5
  }'
```
