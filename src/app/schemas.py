from pydantic import BaseModel, Field


# 1. What the user sends to /predict
class PredictRequest(BaseModel):
    feature_1: float = Field(..., description="First input feature (e.g., pressure)")
    feature_2: float = Field(..., description="Second input feature (e.g., temperature)")


# 2. What your API sends back from /predict
class PredictResponse(BaseModel):
    prediction: float


# 3. What the user sends to /predict/batch (a list of items)
class BatchPredictRequest(BaseModel):
    items: list[PredictRequest]


# 4. What your API sends back from /predict/batch
class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
