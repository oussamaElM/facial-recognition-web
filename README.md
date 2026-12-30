# FacePair · Facial recognition web demo

A local-only face similarity demonstration with two separate modes:
- **One-to-one comparison:** an adult voluntarily supplies two photos for the same claimed identity; the application compares model embeddings.
- **Fixed fictional gallery:** compare a selected, downloaded AI-generated variant or held-out example against four checksum-pinned fictional references. This mode has no photo upload, arbitrary gallery import, real-person database or identity registration.

Neither mode identifies unknown real people, tracks people, collects names, uses a camera, or makes access-control decisions.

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

The explicit model download fetches the two official model weights (about 37 MiB) and verifies fixed SHA-256 hashes before installing them. If verified weights are already present locally, that command skips downloads; the source archive contains no model binaries. The demo itself runs offline after setup.

Open **http://127.0.0.1:3000**. To choose different free loopback ports, set `PORT` and `BACKEND_PORT` before launching. Stop both processes with Ctrl+C.

Upload one clear, opaque JPEG or PNG portrait per panel (photos with transparent pixels are rejected). Confirm both images were provided voluntarily with explicit consent, then hit Compare Photos. The score is cosine similarity (−1 to 1), **not an identity probability**. Reset all clears the page state.

### Optional public synthetic gallery

The base 1:1 demo works without gallery data. To explicitly install the fixed public fictional sample from [willalexm/synthetic-identity-faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces) (CC BY 4.0):

```bash
python -m pip install -r requirements-gallery.txt
python scripts/setup_gallery.py --download-public
python scripts/setup_gallery.py --verify-local
python scripts/run_local.py
```

Select **Fictional gallery** in the mode selector, choose an available fictional query example and confirm its purpose. The bounded download uses a pinned source revision/crop checksums and transfers only selected parquet ranges (3.42 MiB in the tested install, no full shard). It saves four fictional reference crops, six fixed fictional query crops and a local embedding index in the ignored `gallery-data/` directory. All inference and subsequent validation work offline. The data is not redistributed in the source package. This is a small fixed demo, not a general real-face lookup tool.

Full attribution, selection, data and threshold limitations: [docs/GALLERY-DATASET.md](docs/GALLERY-DATASET.md).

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
Browser results; no persisted user-uploaded images or embeddings
```

The optional gallery uses the same one-operation reservation, local models, and a fixed query token (no image upload) instead of pair payloads. Only preapproved fictional crops are previewed. A bounded JSON index is verified against reference crop hashes and model hashes, and reference vectors are re-derived from those crops at startup. A held-out example shows the unknown response; weak or ambiguous results reveal no candidate ID.

The backend is single-process and validates 6 MiB/file and at most 12 megapixels / 4096 px per dimension. After a comparison starts, cancellation discards the response but the backend remains busy until the current model operation actually finishes; no second photo pair is queued. The UI checks preview dimensions locally before enabling Compare; the backend independently validates format, dimensions, opacity and complete decoding before inference, rejects multi-frame and non-JPEG/PNG inputs, and resizes large valid inputs for detection. It does not accept image URLs or third-party identity queries. User-uploaded images and query embeddings are not deliberately saved to disk by the app. The optional setup command deliberately stores only the ten fixed synthetic crops and four-reference index locally. Process memory, browser, OS swap/crash dumps, extensions, and selected local files are outside a guaranteed forensic deletion model. Do not run with public interfaces, proxies, logging, telemetry, or multiple users. No authentication, TLS or liveness testing is implemented. This is not production-ready.

## Model provenance, parameters and limits

| Model | Origin and notice | SHA-256 |
|---|---|---|
| YuNet detection, March 2023 | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT license in `models/LICENSE-YuNet.txt` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| SFace embedding, December 2021 | [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), Apache 2.0 license in `models/LICENSE-SFace.txt` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

Upstream [OpenCV face recognition tutorial](https://docs.opencv.org/4.13.0/d0/dd4/tutorial_dnn_face.html) describes a 0.363 SFace cosine threshold from an example benchmark. This demo uses an illustrative deadband around it:
- **Match-like:** score ≥ 0.413
- **No match:** score ≤ 0.313
- **Uncertain:** between those limits

The decision uses the same cosine score shown in the interface, rounded to five decimals before applying the thresholds. These are not calibrated for any particular population, camera, deployment, or acceptable false-match/false-reject rate; the synthetic smoke tests below do not establish real accuracy. Detector confidence is not identity confidence. Exactly one *detected* face is required; detection may miss background faces. Lighting, pose, occlusion, aging and demographic effects may cause errors. A photo may be replayed or fabricated. Never use this tool as an identity document, security/attendance/access system, for surveillance, or for consequential decisions.

Gallery thresholds are separate: top score ≤0.35 is unknown; top score ≥0.60 and top-two margin ≥0.12 is match-like; otherwise uncertain. None is calibrated for real people or large galleries. Scores come from four fictional reference identities only.

The model-directory licenses above are the upstream notices. Training-data provenance and downstream commercial/biometric compliance have not been independently evaluated; obtain an appropriate legal, privacy and model-license review before commercial or institutional use. The demo is provided for private local evaluation only.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Real-model smoke tests use fictional adult portraits generated specifically for this demo, not any owner's, client's or employer's photos. They are downscaled/grayscale fixtures: a slight brightness/compression variant of the first portrait, a separate synthetic portrait, a composed two-face input, and a blank image. They test execution, rejection cases and thresholds, not population accuracy. The tests also check malformed/ambiguous JSON and base64, transparent and non-image inputs, GIFs, size/pixel caps, consent, unexpected fields, response schema, rounded threshold decisions, no-cache headers and Host checks. Lifecycle and setup regressions verify correct reservation ownership after cancellation, timeout/disconnect release, Node upstream cancellation, concurrent model downloads, checksum/size failure cleanup and launcher failure on occupied ports.

When the gallery sample is installed, the test suite also exercises all six real gallery query outcomes, index/asset tampering, fixed tokens only, download bounds and shared cancellation. Without the optional sample, the real-gallery tests are skipped; the base verification and offline gallery unit tests still run. No network is used by unit or browser tests.

The optional browser integration test launches the same local Node and Python entrypoint (requires Playwright and Chromium):
```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_smoke.py
```
The browser smoke test checks consent gating, real model outcomes, reset, navigation/BFCache event state clearing, invalid preview dimensions, delayed-response cancellation, viewport width and empty web storage. If installed, the gallery is also exercised for four variant matches, unknown, uncertain, explicit confirmation and mode-switch cancellation with a fixed-token-only request. No test connects to outside services or uploads any photo to a public endpoint.

## Project tree

- `backend/` – validation, local OpenCV inference, FastAPI API.
- `frontend/` – native Node server and responsive HTML/CSS/JS.
- `models/` – model-license notices and explicitly downloaded weights.
- `scripts/` – checksum model downloader, opt-in bounded public synthetic gallery setup, local launcher.
- `docs/GALLERY-DATASET.md` – gallery attribution, fixed selection and limitations.
- `tests/` – deterministic test fixtures, unit/HTTP/browser tests.
