FROM python:3.11-slim

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY src/ ./src/

# Install your app and its dependencies
RUN pip install --no-cache-dir .

# Cloud Run listens on port 8080 by default
ENV PORT=8080
EXPOSE 8080

# Start FastAPI with Uvicorn
CMD ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
