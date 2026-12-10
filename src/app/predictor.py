import io
import joblib
from google.cloud import storage
from src.app.schemas import PredictRequest, PredictResponse


# 1. Download the .joblib file from GCS into memory
def load_model_from_gcs(bucket_name: str, blob_name: str):
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    # Download bytes directly into memory (no messy temp files needed)
    model_bytes = blob.download_as_bytes()
    model = joblib.load(io.BytesIO(model_bytes))
    return model


# 2. Turn the request into a 2D list and run model.predict()
def make_prediction(model, request: PredictRequest) -> PredictResponse:
    # Scikit-learn models expect a 2D list: [[feature_1, feature_2]]
    features = [[request.feature_1, request.feature_2]]
    raw_prediction = model.predict(features)[0]

    return PredictResponse(prediction=float(raw_prediction))
