# Centrifugal Pump Failure API

A FastAPI service deployed on Google Cloud Run that predicts pump failure risk from live sensor data (`pressure_psi`, `temperature_f`, `flow_rate_gpm`, `vibration_mm_s`).

## Live Links
* **Interactive API Docs:** https://ml-inference-service-488086626359.us-central1.run.app/docs
* **Health Status:** https://ml-inference-service-488086626359.us-central1.run.app/health
* **Metrics:** https://ml-inference-service-488086626359.us-central1.run.app/metrics
* **Demo Key:** `demo-pump-key` (click **Authorize** in `/docs` to test `/predict`)

## Architecture & Design
* **Model Storage:** Loads serialized `.joblib` models from Google Cloud Storage at startup so weights update without container rebuilds.
* **Input Validation:** Uses Pydantic constraints (`pressure_psi > 0`, `flow_rate_gpm >= 0`, `vibration_mm_s >= 0`) to block invalid sensor readings.
* **Observability & CI:** Tracks prediction volume and alert rates via `/metrics` and runs `pytest` checks through GitHub Actions.

## Sample Request
```bash
curl -X POST "https://ml-inference-service-488086626359.us-central1.run.app/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pump-key" \
  -d '{"pressure_psi": 110.0, "temperature_f": 205.0, "flow_rate_gpm": 400.0, "vibration_mm_s": 4.5}'
```
