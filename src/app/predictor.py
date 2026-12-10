import io
import joblib
import pandas as pd
from google.cloud import storage
from src.app.schemas import PredictRequest, PredictResponse, PumpStatus

def load_model_from_gcs(bucket_name: str, blob_name: str):
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    model_bytes = blob.download_as_bytes()
    return joblib.load(io.BytesIO(model_bytes))

def make_prediction(model, request: PredictRequest) -> PredictResponse:
    # Build a 1-row DataFrame with the exact column names used during training
    input_df = pd.DataFrame([{
        "pressure_psi": request.pressure_psi,
        "temperature_f": request.temperature_f,
        "flow_rate_gpm": request.flow_rate_gpm,
        "vibration_mm_s": request.vibration_mm_s,
    }])

    # Get probability of failure (class 1)
    failure_prob = float(model.predict_proba(input_df)[0][1])
    status = PumpStatus.FAILURE_RISK if failure_prob >= 0.5 else PumpStatus.NORMAL

    return PredictResponse(
        status=status,
        failure_probability=round(failure_prob, 4),
    )
