"""Image validation and 1:1 inference; no persistence or remote inference."""
from __future__ import annotations
import base64
import binascii
import hashlib
import io
import math
import threading
import warnings
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 6 * 1024 * 1024
MAX_DIMENSION = 4096
MAX_PIXELS = 12_000_000
MAX_INFERENCE_DIMENSION = 1280
MIN_FACE_PIXELS = 48
MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"
MODEL_HASHES = {
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_recognition_sface_2021dec.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}
# Example benchmark threshold from SFace/OpenCV: 0.363.
# An illustrative deadband avoids implying precision around that threshold.
NO_MATCH_MAX = 0.313
MATCH_MIN = 0.413
SCORE_DECIMALS = 5

class InputError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)

def decode_image(value: object, label: str) -> np.ndarray:
    if not isinstance(value, str) or not value:
        raise InputError("missing_image", f"{label}: choose one JPEG or PNG photo.")
    if len(value) > 4 * math.ceil(MAX_IMAGE_BYTES / 3):
        raise InputError("image_too_large", f"{label}: file must be at most 6 MiB.")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise InputError("invalid_encoding", f"{label}: malformed image encoding.") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise InputError("image_too_large", f"{label}: file must be nonempty and at most 6 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in {"JPEG", "PNG"} or getattr(image, "n_frames", 1) != 1:
                    raise InputError("invalid_format", f"{label}: use a single-frame JPEG or PNG.")
                w, h = image.size
                if min(w, h) < 64 or max(w, h) > MAX_DIMENSION or w*h > MAX_PIXELS:
                    raise InputError("invalid_dimensions", f"{label}: use 64–4096 px on each side and at most 12 MP.")
                image.verify()
            with Image.open(io.BytesIO(raw)) as image:
                # A transparent PNG can store a completely different invisible RGB portrait.
                # Do not compare pixels the user cannot see in the browser preview.
                if "A" in image.getbands() or "transparency" in image.info:
                    if image.convert("RGBA").getchannel("A").getextrema() != (255, 255):
                        raise InputError("transparent_image", f"{label}: use an opaque photo; transparent pixels cannot be compared.")
                image = ImageOps.exif_transpose(image).convert("RGB")
                rgb = np.asarray(image)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except InputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise InputError("invalid_dimensions", f"{label}: image exceeds safe dimensions.") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, cv2.error):
        raise InputError("invalid_image", f"{label}: cannot decode this photo; try another JPEG or PNG.") from None

def decision_score(score: float) -> float:
    """Quantize once so the displayed score and reported decision agree."""
    if not math.isfinite(score) or not -1.0001 <= score <= 1.0001:
        raise RuntimeError("Non-finite or invalid model output.")
    return round(max(-1.0, min(1.0, score)), SCORE_DECIMALS)

def classify_score(score: float) -> str:
    score = decision_score(score)
    if score >= MATCH_MIN:
        return "match"
    if score <= NO_MATCH_MAX:
        return "no_match"
    return "uncertain"

def verify_model_files(directory: Path) -> None:
    for filename, expected in MODEL_HASHES.items():
        p = directory / filename
        if not p.is_file():
            raise RuntimeError(f"Missing model: {filename}. Run python scripts/download_models.py.")
        with p.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Model integrity check failed: {filename}.")

class FaceEngine:
    """OpenCV YuNet detector + SFace embedder. Lock protects mutable DNN objects."""
    def __init__(self, directory: Path = MODEL_ROOT):
        verify_model_files(directory)
        self.detector = cv2.FaceDetectorYN.create(
            str(directory / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.80, 0.30, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(directory / "face_recognition_sface_2021dec.onnx"), ""
        )
        self.lock = threading.Lock()

    def _feature(self, image: np.ndarray, label: str) -> np.ndarray:
        h, w = image.shape[:2]
        scale = min(1.0, MAX_INFERENCE_DIMENSION / max(h, w))
        if scale < 1:
            image = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image)
        count = 0 if faces is None else len(faces)
        if count == 0:
            raise InputError("no_face", f"{label}: no face detected. Try a clear, front-facing portrait.")
        if count != 1:
            raise InputError("multiple_faces", f"{label}: multiple faces detected. Use a photo of one person only.")
        face = faces[0]
        if not np.isfinite(face).all() or min(face[2], face[3]) < MIN_FACE_PIXELS or face[14] < 0.90:
            raise InputError("low_quality", f"{label}: the detected face is too small or detection is uncertain. Try a closer, well-lit portrait.")
        aligned = self.recognizer.alignCrop(image, face)
        feature = self.recognizer.feature(aligned)
        if not np.isfinite(feature).all() or not np.linalg.norm(feature) > 0:
            raise RuntimeError("Invalid embedding.")
        return feature

    def embed(self, image: np.ndarray, label: str) -> np.ndarray:
        """Compute a normalized local embedding; never persist a query embedding."""
        with self.lock:
            feature = self._feature(image, label).reshape(-1).astype(np.float64)
        if feature.shape != (128,) or not np.isfinite(feature).all():
            raise RuntimeError("Unexpected embedding dimensions.")
        norm = np.linalg.norm(feature)
        if not math.isfinite(float(norm)) or norm <= 0:
            raise RuntimeError("Invalid embedding norm.")
        return feature / norm

    def compare(self, first: np.ndarray, second: np.ndarray) -> tuple[float, str]:
        with self.lock:
            feature_a = self._feature(first, "Reference photo")
            feature_b = self._feature(second, "Comparison photo")
            score = float(self.recognizer.match(feature_a, feature_b, cv2.FaceRecognizerSF_FR_COSINE))
            score = decision_score(score)
            return score, classify_score(score)
