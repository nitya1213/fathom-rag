# One image for both the API and the Streamlit UI (different commands in docker-compose.yml).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/huggingface

WORKDIR /app

# CPU-only PyTorch wheel first, then the same pinned versions as setup.ps1 and CI. The lock is
# universal, so its Linux-only CUDA packages (nvidia-*, triton; ~3 GB) are filtered out; the CPU
# wheel (2.5.1+cpu) satisfies the lock's torch==2.5.1 pin.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

COPY requirements.lock .
RUN grep -vE '^(nvidia-|triton)' requirements.lock > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && python -c "import torch; assert not torch.cuda.is_available() and '+cpu' in torch.__version__, torch.__version__"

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
