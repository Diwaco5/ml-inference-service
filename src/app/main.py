import logging
import os
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException
from src.app.predictor import load_model_from_gcs, make_prediction
from src.app.schemas import BatchPredictRequest, BatchPredictResponse, PredictRequest, PredictResponse

# 1. Set up a clean, beginner-friendly logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# 2. Load the model safely when the app starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting app and loading model from GCS...")
    try:
        bucket_name = os.getenv("GCS_BUCKET_NAME", "project-cfa862ad-3310-44b6-82d-ml-models")
        blob_name = os.getenv("MODEL_BLOB_NAME", "model.joblib")
        app.state.model = load_model_from_gcs(bucket_name, blob_name)
        logger.info("Model loaded successfully!")
    except Exception as error:
        logger.error(f"Could not load model on startup: {error}")
        app.state.model = None
    yield
    logger.info("Shutting down app...")


app = FastAPI(title="ML Inference API", lifespan=lifespan)


# 3. Simple API key check
def check_api_key(x_api_key: str = Header(...)):
    expected_key = os.getenv("API_KEY")
    if x_api_key != expected_key:
        logger.warning("Unauthorized request: invalid API key")
        raise HTTPException(status_code=401, detail="Invalid API Key")


# 4. Health check endpoint (no API key needed)
@app.get("/health")
def health_check():
    model_ready = getattr(app.state, "model", None) is not None
    return {"status": "healthy", "model_loaded": model_ready}


# 5. Single prediction endpoint
@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(check_api_key)])
def predict(request: PredictRequest):
    if getattr(app.state, "model", None) is None:
        logger.error("Prediction failed: model is not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded")

    logger.info("Running single prediction")
    result = make_prediction(app.state.model, request)
    return result


# 6. Batch prediction endpoint
@app.post("/predict/batch", response_model=BatchPredictResponse, dependencies=[Depends(check_api_key)])
def predict_batch(request: BatchPredictRequest):
    if getattr(app.state, "model", None) is None:
        logger.error("Batch prediction failed: model is not loaded")
        raise HTTPException(status_code=503, detail="Model not loaded")

    logger.info(f"Running batch prediction for {len(request.items)} items")
    results = [make_prediction(app.state.model, item) for item in request.items]
    return BatchPredictResponse(predictions=results)
