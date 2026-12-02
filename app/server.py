"""FastAPI server: mounts the Gradio UI at / and adds a JSON /predict endpoint.

Run: uvicorn app.server:app --host 0.0.0.0 --port 8000
  - UI:   http://localhost:8000/
  - API:  POST http://localhost:8000/predict  (multipart file=<image>; optional threshold override)
"""
from __future__ import annotations

import io

import skimage.io
import gradio as gr
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.app import run_analysis, analyzer, demo

api = FastAPI(title="Chest X-ray Analyzer API")


@api.get("/health")
def health():
    return {"status": "ok", "fine_tuned": analyzer.fine_tuned,
            "img_size": analyzer.img_size, "findings": analyzer.labels}


@api.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float | None = Form(None)):
    """Analyze an uploaded image. `threshold` is an optional *global* detection-floor
    override; omit it to use the per-finding thresholds (the default)."""
    data = await file.read()
    img = skimage.io.imread(io.BytesIO(data))
    r = run_analysis(img, floors=threshold)
    return JSONResponse({"scores": r["scores"], "report": r["report"]})


# Mount the Gradio UI at the root path.
app = gr.mount_gradio_app(api, demo, path="/")
