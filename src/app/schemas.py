from enum import StrEnum
from pydantic import BaseModel, Field

class PumpStatus(StrEnum):
    NORMAL = "Normal"
    FAILURE_RISK = "Failure Risk"

# 1. Sensor readings sent to /predict
class PredictRequest(BaseModel):
    pressure_psi: float = Field(..., gt=0, description="Discharge pressure in PSI")
    temperature_f: float = Field(..., description="Fluid temperature in Fahrenheit")
    flow_rate_gpm: float = Field(..., ge=0, description="Flow rate in gallons per minute")
    vibration_mm_s: float = Field(..., ge=0, description="Motor vibration in mm/s")

# 2. Clear engineering prediction returned by /predict
class PredictResponse(BaseModel):
    status: PumpStatus
    failure_probability: float

# 3. Batch request and response
class BatchPredictRequest(BaseModel):
    items: list[PredictRequest]

class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
