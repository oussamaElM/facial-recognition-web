"""Loopback-only FastAPI service for voluntary image comparison."""
from __future__ import annotations
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .engine import FaceEngine, InputError, MAX_IMAGE_BYTES, MATCH_MIN, NO_MATCH_MAX, decode_image

MAX_BODY_BYTES = 2 * ((MAX_IMAGE_BYTES + 2) // 3 * 4) + 2048
MODEL = "OpenCV YuNet 2023mar + SFace 2021dec"
log = logging.getLogger(__name__)

def reply(data: dict[str, Any], status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    app.state.inflight = False
    try:
        app.state.engine = FaceEngine()
    except Exception:
        # No image data exists at startup, and details never return to browser.
        log.exception("Model initialization failed; see setup instructions.")
    yield
    app.state.engine = None

app = FastAPI(title="FacePair local demo", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

@app.get("/health")
async def health():
    ready = app.state.engine is not None
    return reply({"ready": ready, "model": MODEL, "retention": "none", "scope": "1:1 local demonstration"}, 200 if ready else 503)

def error(code: str, message: str, status: int = 400) -> JSONResponse:
    return reply({"error": code, "message": message}, status)

async def bounded_json(request: Request) -> dict:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise InputError("invalid_content_type", "Use JSON with two encoded JPEG/PNG images.")
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
        raise InputError("body_too_large", "The request exceeds the file-size limit.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise InputError("body_too_large", "The request exceeds the file-size limit.")
        body.extend(chunk)
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError):
        raise InputError("invalid_json", "Malformed JSON request.") from None
    if not isinstance(data, dict) or set(data) != {"consent", "reference", "comparison"}:
        raise InputError("invalid_payload", "Provide consent, a reference photo, and a comparison photo only.")
    if data["consent"] is not True:
        raise InputError("consent_required", "Both photos must be voluntarily provided by the same claimed person or with their explicit permission.")
    return data

def perform(data: dict) -> dict:
    a = decode_image(data["reference"], "Reference photo")
    b = decode_image(data["comparison"], "Comparison photo")
    score, outcome = app.state.engine.compare(a, b)
    return {
        "outcome": outcome,
        "cosine_similarity": round(score, 5),
        "thresholds": {"no_match_max": NO_MATCH_MAX, "match_min": MATCH_MIN},
        "model": MODEL,
        "limitations": "Similarity is not identity proof, a probability, or a liveness test.",
    }

@app.post("/api/verify")
async def verify(request: Request):
    # This single-process demo accepts one operation at a time. Never queue photos.
    if app.state.inflight:
        return error("busy", "A comparison is already running; try again shortly.", 429)
    app.state.inflight = True
    try:
        data = await asyncio.wait_for(bounded_json(request), timeout=20)
        if app.state.engine is None:
            return error("models_unavailable", "Local models are not loaded. Complete model setup and restart.", 503)
        return reply(await asyncio.to_thread(perform, data))
    except InputError as exc:
        status = 413 if exc.code in {"body_too_large", "image_too_large"} else 422
        if exc.code == "invalid_content_type":
            status = 415
        return error(exc.code, str(exc), status)
    except (TimeoutError, ClientDisconnect):
        return error("request_incomplete", "The request did not finish.", 408)
    except Exception:
        # Never log the submitted request, input bytes, faces, embeddings or cosine score.
        log.error("Local inference failed.")
        return error("processing_failed", "Comparison could not be completed. Try another pair of photos.", 500)
    finally:
        app.state.inflight = False
