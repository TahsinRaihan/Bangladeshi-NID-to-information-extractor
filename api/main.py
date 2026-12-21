"""FastAPI service (Execution Plan Step 28).

  POST /v1/extract   multipart: front, back -> JSON (Execution Plan Step 26)
  GET  /health       models loaded + versions

Rules:
  - load all ONNX models ONCE at startup
  - images stay in memory only; never written to disk
  - logs: request id, timings, flags, model versions. NO names, numbers or images
"""

from __future__ import annotations

from fastapi import FastAPI, File, UploadFile

app = FastAPI(title="NID Extraction API", version="0.1.0")


@app.get("/health")
def health() -> dict:
    raise NotImplementedError("Execution Plan Step 28")


@app.post("/v1/extract")
async def extract(front: UploadFile = File(...), back: UploadFile = File(...)) -> dict:
    raise NotImplementedError("Execution Plan Step 28")
