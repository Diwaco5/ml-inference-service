# Production ML Inference Service (FastAPI + GCS + Cloud Run)

A containerized machine learning inference microservice built with **FastAPI**, **Pydantic**, and **Scikit-learn**, decoupling model storage (**Google Cloud Storage**) from serverless compute (**Google Cloud Run**).

## Key Features
- **Decoupled Storage:** Loads `.joblib` artifacts from GCS on startup via FastAPI `lifespan`.
- **Strict Validation:** Enforces request/response schemas with Pydantic.
- **Endpoints:** `/health`, `/predict`, and `/predict/batch` secured with `X-API-Key` authentication.
- **CI/CD:** Automated `pytest` suite running via GitHub Actions on every push.
