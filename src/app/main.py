"""Wine cultivar classifier API: FastAPI + the LiteRT runtime (no full TensorFlow at serving time)."""

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, create_model

from schema import CLASSES, FEATURES

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")

# One required, non-negative float per chemical measurement; unknown fields are rejected.
WineSample = create_model(
    "WineSample",
    __config__=ConfigDict(extra="forbid"),
    **{name: (float, Field(ge=0)) for name in FEATURES},
)


class PredictRequest(BaseModel):
    instances: list[WineSample] = Field(min_length=1, max_length=1000)  # type: ignore[valid-type]


class Model:
    """TF Lite model + metadata. The interpreter is not thread-safe, so calls are serialised."""

    def __init__(self, model_dir):
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        if self.metadata["features"] != FEATURES or self.metadata["classes"] != CLASSES:
            raise RuntimeError("model metadata does not match the API schema")
        self.interpreter = Interpreter(model_path=str(model_dir / "model.tflite"))
        self.input = self.interpreter.get_input_details()[0]["index"]
        self.output = self.interpreter.get_output_details()[0]["index"]
        self.lock = threading.Lock()

    def predict(self, x):
        with self.lock:
            self.interpreter.resize_tensor_input(self.input, x.shape)
            self.interpreter.allocate_tensors()
            self.interpreter.set_tensor(self.input, x)
            self.interpreter.invoke()
            return self.interpreter.get_tensor(self.output).copy()


@asynccontextmanager
async def lifespan(app):
    app.state.model = Model(MODEL_DIR)  # fail at startup, not on the first request
    yield


app = FastAPI(title="Wine Cultivar Classifier", version=os.environ.get("APP_VERSION", "dev"), lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return TEMPLATES.TemplateResponse(request, "index.html", {"features": FEATURES,
                                                              "meta": request.app.state.model.metadata})


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.model.metadata["model_version"]}


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.model.metadata


@app.post("/predict")
def predict(body: PredictRequest, request: Request):
    model = request.app.state.model
    x = np.array([[getattr(s, f) for f in FEATURES] for s in body.instances], dtype=np.float32)
    probabilities = model.predict(x)
    return {
        "model_version": model.metadata["model_version"],
        "predictions": [
            {"cultivar": CLASSES[int(p.argmax())],
             "probabilities": {c: round(float(v), 4) for c, v in zip(CLASSES, p)}}
            for p in probabilities
        ],
    }
