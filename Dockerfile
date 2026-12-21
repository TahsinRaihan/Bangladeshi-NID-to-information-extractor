# Production image for the NID extraction API (Execution Plan Step 28).
# Runs ONNX models only: no Ultralytics, no Paddle inside this image.
# Skeleton: not built yet.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements/env-serve.txt requirements/env-serve.txt
RUN pip install --no-cache-dir -r requirements/env-serve.txt

COPY nid/ nid/
COPY api/ api/
COPY configs/pipeline.yaml configs/pipeline.yaml
# Model files are not in git. Copy them in at build time from the model store.
COPY models/ models/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
