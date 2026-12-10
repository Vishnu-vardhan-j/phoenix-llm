# Build from the repository root:
#   docker build -f deployment/Dockerfile -t phoenix-llm:dev .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

COPY requirements.txt deployment/requirements-docker.txt /tmp/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        -r /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app

# Model weights and indexes are mounted at runtime; never baked into the image.
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
