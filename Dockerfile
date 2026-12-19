# One image for both the API and the Streamlit UI (different commands in docker-compose.yml).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/huggingface

WORKDIR /app

# CPU-only PyTorch wheel first so sentence-transformers does not pull CUDA builds.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY frontend ./frontend
COPY scripts ./scripts
COPY data/sample_documents ./data/sample_documents
COPY data/structured ./data/structured
COPY data/evaluation_dataset ./data/evaluation_dataset

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /models/huggingface /app/data \
    && chown -R appuser:appuser /app /models
USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
