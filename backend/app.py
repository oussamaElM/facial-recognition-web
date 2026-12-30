"""Loopback-only FastAPI service for voluntary image comparison."""
from __future__ import annotations
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .engine import FaceEngine, InputError, MAX_IMAGE_BYTES, MATCH_MIN, NO_MATCH_MAX, decode_image, decision_score, classify_score

BODY_TIMEOUT_SECONDS = 20
MAX_BODY_BYTES = 2 * ((MAX_IMAGE_BYTES + 2) // 3 * 4) + 2048
MODEL = "OpenCV YuNet 2023mar + SFace 2021dec"
log = logging.getLogger(__name__)
from .gallery import GalleryIndex, DATASET, SOURCE, REVISION
GALLERY_BODY_LIMIT = 4096

def reply(data: dict[str, Any], status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    app.state.gallery = None
    app.state.inflight = None
    try:
        app.state.engine = FaceEngine()
    except Exception:
        # No image data exists at startup, and details never return to browser.
        log.exception("Model initialization failed; see setup instructions.")
    if app.state.engine is not None:
        try:
            app.state.gallery = GalleryIndex.load(app.state.engine)
        except Exception:
            # Gallery is optional. Missing or invalid local data must not break
            # consent-based two-photo mode or fall back to arbitrary lookup.
            log.info("Fixed fictional gallery not installed or invalid; see setup instructions.")
    yield
    app.state.gallery = None
    app.state.engine = None

app = FastAPI(title="FacePair local demo", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

@app.get("/health")
async def health():
    ready = app.state.engine is not None
    return reply({"ready": ready, "gallery_ready": getattr(app.state,"gallery",None) is not None,
                  "model": MODEL, "retention": "no user query retention",
                  "scope": "1:1 local verification and fixed fictional gallery demo"}, 200 if ready else 503)

def error(code: str, message: str, status: int = 400) -> JSONResponse:
    return reply({"error": code, "message": message}, status)

def unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result

def reject_nonfinite(value: str):
    raise ValueError("Non-finite JSON number")

async def bounded_json(request: Request, fields=None, body_limit=MAX_BODY_BYTES) -> dict:
    if fields is None:
        fields = {"consent","reference","comparison"}
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise InputError("invalid_content_type", "Use the JSON payload for the selected demo mode.")
    length = request.headers.get("content-length")
    if length is not None:
        # Bound the length of the decimal representation before int() (Python's
        # integer parser rejects thousands of digits; untrusted headers must not 500).
        if len(length) > 20 or not length.isascii() or not length.isdigit() or int(length) > body_limit:
            raise InputError("body_too_large", "The request exceeds the file-size limit.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > body_limit:
            raise InputError("body_too_large", "The request exceeds the file-size limit.")
        body.extend(chunk)
    try:
        data = json.loads(body, object_pairs_hook=unique_object, parse_constant=reject_nonfinite)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError):
        raise InputError("invalid_json", "Malformed JSON request.") from None
    if not isinstance(data, dict) or set(data) != fields:
        raise InputError("invalid_payload", "Provide only the exact fields for the selected demo mode.")
    if data["consent"] is not True:
        consent_message = ("Confirm that this is a fixed fictional gallery example, not a real-person search."
                           if "query" in fields else
                           "Both photos must be voluntarily provided by the same claimed person or with their explicit permission.")
        raise InputError("consent_required",consent_message)
    return data

def perform(data: dict) -> dict:
    a = decode_image(data["reference"], "Reference photo")
    b = decode_image(data["comparison"], "Comparison photo")
    score, _ = app.state.engine.compare(a, b)
    score = decision_score(score)
    return {
        "outcome": classify_score(score),
        "cosine_similarity": score,
        "thresholds": {"no_match_max": NO_MATCH_MAX, "match_min": MATCH_MIN},
        "model": MODEL,
        "limitations": "Similarity is not identity proof, a probability, or a liveness test.",
    }

async def run_operation(request: Request, operation, fields=None, body_limit=MAX_BODY_BYTES, gallery=False):
    # Reserve before reading input. The worker, not a disconnected caller, owns
    # the reservation once inference starts. Never queue another pair of photos.
    if app.state.inflight:
        return error("busy", "A previous comparison is still finishing; try again shortly.", 429)
    reservation = object()
    app.state.inflight = reservation
    worker = None

    def release():
        if app.state.inflight is reservation:
            app.state.inflight = None

    def worker_finished(task: asyncio.Task):
        # A canceled HTTP handler will no longer await this task. Consume its
        # exception without logging image data, then release only its own reservation.
        try:
            if not task.cancelled():
                task.exception()
        finally:
            release()

    try:
        data = await asyncio.wait_for(bounded_json(request,fields,body_limit), timeout=BODY_TIMEOUT_SECONDS)
        if app.state.engine is None:
            return error("models_unavailable", "Local models are not loaded. Complete model setup and restart.", 503)
        if gallery and getattr(app.state,"gallery",None) is None:
            return error("gallery_unavailable", "Install and validate the fixed public fictional gallery sample, then restart.", 503)
        worker = asyncio.create_task(asyncio.to_thread(operation, data))
        worker.add_done_callback(worker_finished)
        return reply(await asyncio.shield(worker))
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
        # Before a worker starts, a timeout/disconnect/validation error must
        # release promptly. After start, the completion callback releases it.
        if worker is None:
            release()


@app.post("/api/verify")
async def verify(request: Request):
    return await run_operation(request,perform)

@app.get("/api/gallery")
async def gallery_metadata():
    gallery=getattr(app.state,"gallery",None)
    if gallery is None:
        return reply({"ready":False,"dataset":DATASET,"source":SOURCE,"revision":REVISION,
                      "license":"CC BY 4.0","reference_count":0,"queries":[],
                      "setup":"Run python scripts/setup_gallery.py --download-public after installing requirements-gallery.txt, then restart."},503)
    return reply(gallery.metadata())

@app.get("/api/gallery/query/{token}")
async def gallery_query(token: str):
    gallery=getattr(app.state,"gallery",None)
    if gallery is None:
        return error("gallery_unavailable","Fixed fictional gallery not installed.",503)
    try:
        data,media_type=gallery.query_asset(token)
    except InputError:
        return error("invalid_query","Unknown fictional query example.",404)
    return Response(data,media_type=media_type,headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"})

def perform_gallery(data: dict) -> dict:
    return app.state.gallery.lookup(app.state.engine,data["query"])

@app.post("/api/gallery/lookup")
async def gallery_lookup(request: Request):
    return await run_operation(request,perform_gallery,fields={"consent","query"},body_limit=GALLERY_BODY_LIMIT,gallery=True)
