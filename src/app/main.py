import logging
import os
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException
from src.app.predictor import load_model_from_gcs, make_prediction
from src.app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
    PumpStatus,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Pump Failure Inference API...")
    app.state.metrics = {"total_predictions": 0, "failure_alerts": 0}
    try:
        bucket_name = os.getenv("GCS_BUCKET_NAME", "project-cfa862ad-3310-44b6-82d-ml-models")
        blob_name = os.getenv("MODEL_BLOB_NAME", "model.joblib")
        app.state.model = load_model_from_gcs(bucket_name, blob_name)
        logger.info("Pump failure model loaded from GCS!")
    except Exception as error:
        logger.error(f"Could not load model on startup: {error}")
        app.state.model = None
    yield
    logger.info("Shutting down app...")

app = FastAPI(title="Centrifugal Pump Failure API", lifespan=lifespan)

def check_api_key(x_api_key: str = Header(...)):
    expected_key = os.getenv("API_KEY")
    if x_api_key != expected_key:
        logger.warning("Unauthorized request: invalid API key")
        raise HTTPException(status_code=401, detail="Invalid API Key")

@app.get("/health")
def health_check():
    model_ready = getattr(app.state, "model", None) is not None
    return {"status": "healthy", "model_loaded": model_ready}

@app.get("/metrics")
def get_metrics():
    metrics = getattr(app.state, "metrics", {"total_predictions": 0, "failure_alerts": 0})
    total = metrics["total_predictions"]
    alerts = metrics["failure_alerts"]
    alert_rate = round(alerts / total, 4) if total > 0 else 0.0
    return {
        "total_predictions": total,
        "failure_alerts": alerts,
        "alert_rate": alert_rate,
    }

@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(check_api_key)])
def predict(request: PredictRequest):
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    result = make_prediction(app.state.model, request)

    # Update monitoring counters
    app.state.metrics["total_predictions"] += 1
    if result.status == PumpStatus.FAILURE_RISK:
        app.state.metrics["failure_alerts"] += 1
        logger.warning(f"Pump failure alert triggered! Probability: {result.failure_probability}")

    return result

@app.post("/predict/batch", response_model=BatchPredictResponse, dependencies=[Depends(check_api_key)])
def predict_batch(request: BatchPredictRequest):
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for item in request.items:
        pred = make_prediction(app.state.model, item)
        app.state.metrics["total_predictions"] += 1
        if pred.status == PumpStatus.FAILURE_RISK:
            app.state.metrics["failure_alerts"] += 1
        results.append(pred)

    return BatchPredictResponse(predictions=results)
