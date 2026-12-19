"""Lab 10 inference service.  Run from lab10/:  uvicorn app.main:app --port 8000"""
import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .architectures import build_model
from .preprocess import CLASSES, InputError, raw_features, valid_range, validate_image

LAB = Path(__file__).resolve().parents[1]
REPO = LAB.parent
CFG = yaml.safe_load((LAB / "config.yaml").read_text())

STATE = {"model": None, "load_count": 0}
_log_lock = threading.Lock()


class PredictRequest(BaseModel):
    image: list[list[float]]


class PredictResponse(BaseModel):
    predicted_class: int
    label: str
    confidence: float
    probabilities: list[float]
    model: str
    latency_ms: float


def artifact_name():
    return os.environ.get("MODEL_NAME", CFG["default_artifact"])


def log_path():
    return Path(os.environ.get("REQUEST_LOG", REPO / CFG["serving"]["request_log"]))


def load_artifact(name):
    spec = CFG["artifacts"][name]
    path = REPO / spec["path"]
    return build_model(spec["arch"], path), spec, hashlib.sha256(path.read_bytes()).hexdigest()


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(CFG["serving"]["threads"])
    t0 = time.perf_counter()
    model, spec, sha = load_artifact(artifact_name())       # loaded once, at startup
    with torch.inference_mode():
        model(torch.zeros(1, 1, 28, 28))                    # warm-up call (Lab 9: first call ~2x slower)
    STATE.update(model=model, spec=spec, name=artifact_name(), sha256=sha,
                 load_count=STATE["load_count"] + 1, load_ms=round((time.perf_counter() - t0) * 1000, 1),
                 started=datetime.now(timezone.utc).isoformat())
    yield
    STATE["model"] = None


app = FastAPI(title="Fashion-MNIST classifier", version="1.0", lifespan=lifespan)


def write_log(record):
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record) + "\n"
    with _log_lock, open(path, "a") as f:
        f.write(line)


def _bad_request(detail, t0, image_hash=None):
    write_log({"time": datetime.now(timezone.utc).isoformat(), "status": 400, "input_hash": image_hash,
               "prediction": None, "confidence": None, "latency_ms": None,
               "total_ms": round((time.perf_counter() - t0) * 1000, 4), "error": detail,
               "model": STATE.get("name")})
    return JSONResponse(status_code=400, content={"error": "invalid input", "detail": detail})


@app.exception_handler(RequestValidationError)
async def schema_error(request, exc):
    """Malformed JSON / missing field / non-numbers: 400 with a readable message (FastAPI default is 422)."""
    errs = exc.errors()
    detail = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in errs[:3])
    return _bad_request('request body must be {"image": [[28 numbers] x 28]} - ' + detail, time.perf_counter())


@app.get("/health")
def health():
    spec = STATE.get("spec") or {}
    lo, hi = valid_range(spec["mean"], spec["std"]) if spec else (None, None)
    return {"status": "ok" if STATE["model"] is not None else "not ready",
            "model": STATE.get("name"), "sha256": STATE.get("sha256"),
            "load_count": STATE["load_count"], "load_ms": STATE.get("load_ms"), "started": STATE.get("started"),
            "input_schema": {"shape": [28, 28], "dtype": "float32", "mean": spec.get("mean"),
                             "std": spec.get("std"), "min": lo, "max": hi},
            "output_schema": {"probabilities": 10, "classes": CLASSES}}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    spec = STATE["spec"]
    try:
        x = validate_image(req.image, spec["mean"], spec["std"])
    except InputError as e:
        raw = json.dumps(req.image).encode()
        return _bad_request(str(e), t0, hashlib.sha256(raw).hexdigest()[:16])
    t1 = time.perf_counter()
    with torch.inference_mode():
        probs = torch.softmax(STATE["model"](torch.from_numpy(x)), dim=1)[0].numpy()
    latency = (time.perf_counter() - t1) * 1000
    pred = int(probs.argmax())
    brightness, contrast = raw_features(x, spec["mean"], spec["std"])
    write_log({"time": datetime.now(timezone.utc).isoformat(), "status": 200,
               "input_hash": hashlib.sha256(x.tobytes()).hexdigest()[:16],
               "prediction": pred, "confidence": round(float(probs[pred]), 5),
               "latency_ms": round(latency, 4), "total_ms": round((time.perf_counter() - t0) * 1000, 4),
               "input_brightness": round(brightness, 5), "input_contrast": round(contrast, 5),
               "model": STATE["name"]})
    return {"predicted_class": pred, "label": CLASSES[pred], "confidence": float(probs[pred]),
            "probabilities": [float(p) for p in probs], "model": STATE["name"], "latency_ms": latency}
