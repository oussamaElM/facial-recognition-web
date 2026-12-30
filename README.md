# FacePair · Facial recognition web demo

A private, local-only **one-to-one face similarity** demonstration. An adult voluntarily supplies two photos for the same claimed identity; the application compares model embeddings. It does not identify unknown people, search a database, track people, collect names, use a camera, or make access-control decisions.

## Quick start

Prerequisites: Python 3.11–3.13 (tested on 3.12), Node.js 20+ (tested on 24), and a modern browser.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell equivalent: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_models.py
python scripts/run_local.py
```

The explicit model download fetches the two official model weights (about 37 MiB) and verifies fixed SHA-256 hashes before installing them. If the archive already includes verified weights, that command skips downloads. The demo itself runs offline after setup.

Open **http://127.0.0.1:3000**. To choose different free loopback ports, set `PORT` and `BACKEND_PORT` before launching. Stop both processes with Ctrl+C.

Upload one clear JPEG or PNG portrait per panel. Confirm both images were provided voluntarily with explicit consent, then hit Compare Photos. The score is cosine similarity (−1 to 1), **not an identity probability**. Reset all clears the page state.

## Architecture

```text
Browser (in-memory previews, consent checkbox)
    │ same-origin JSON, with two base64 JPEG/PNG images
    ▼
Node.js HTTP server 127.0.0.1:3000 (no npm dependencies)
    │ bounded body, same-origin/Host checks, no caching
    ▼
FastAPI 127.0.0.1:8000 (no access logging in supported launcher)
    │ bounded body, strict fields, consent, signature + dimensions + full decoding
    ▼
OpenCV YuNet face detection → 5-point alignment → SFace embeddings
    │ exactly one sufficiently clear detected face per input
    ▼
Cosine similarity → MATCH / NO MATCH / UNCERTAIN
    │ only result, score, thresholds, model metadata
    ▼
Browser results; no persistent images, embeddings, or identity database
```

The backend is single-process, accepts one request at a time, validates 6 MiB/file and at most 12 megapixels / 4096 px per dimension, resizes large inputs before detection, rejects multi-frame and non-JPEG/PNG inputs, and does not accept image URLs or third-party identity queries. Images and embeddings are not deliberately saved to disk by the app. Process memory, browser, OS swap/crash dumps, extensions, and selected local files are outside a guaranteed forensic deletion model. Do not run with public interfaces, proxies, logging, telemetry, or multiple users. No authentication, TLS or liveness testing is implemented. This is not production-ready.

## Model provenance, parameters and limits

| Model | Origin and notice | SHA-256 |
|---|---|---|
| YuNet detection, March 2023 | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT license in `models/LICENSE-YuNet.txt` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| SFace embedding, December 2021 | [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), Apache 2.0 license in `models/LICENSE-SFace.txt` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

Upstream [OpenCV face recognition tutorial](https://docs.opencv.org/4.13.0/d0/dd4/tutorial_dnn_face.html) describes a 0.363 SFace cosine threshold from an example benchmark. This demo uses an illustrative deadband around it:
- **Match-like:** score ≥ 0.413
- **No match:** score ≤ 0.313
- **Uncertain:** between those limits

These are not calibrated for any particular population, camera, deployment, or acceptable false-match/false-reject rate; the synthetic smoke tests below do not establish real accuracy. Detector confidence is not identity confidence. Exactly one *detected* face is required; detection may miss background faces. Lighting, pose, occlusion, aging and demographic effects may cause errors. A photo may be replayed or fabricated. Never use this tool as an identity document, security/attendance/access system, for surveillance, or for consequential decisions.

The model-directory licenses above are the upstream notices. Training-data provenance and downstream commercial/biometric compliance have not been independently evaluated; obtain an appropriate legal, privacy and model-license review before commercial or institutional use. The demo is provided for private local evaluation only.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Real-model smoke tests use fictional adult portraits generated specifically for this demo, not any owner's, client's or employer's photos. They are downscaled/grayscale fixtures: a slight brightness/compression variant of the first portrait, a separate synthetic portrait, a composed two-face input, and a blank image. They test execution, rejection cases and thresholds, not population accuracy. The tests also check malformed JSON/base64, non-images, GIFs, size/pixel caps, consent, unexpected fields, response schema, no-cache headers and Host checks.

The optional browser integration test launches the same local Node and Python entrypoint (requires Playwright and Chromium):
```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```
No test connects to outside services or uploads any photo to a public endpoint.

## Project tree

- `backend/` – validation, local OpenCV inference, FastAPI API.
- `frontend/` – native Node server and responsive HTML/CSS/JS.
- `models/` – model-license notices and explicitly downloaded weights.
- `scripts/` – checksum downloader and local launcher.
- `tests/` – deterministic test fixtures, unit/HTTP/browser tests.
