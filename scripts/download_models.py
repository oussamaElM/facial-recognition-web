"""Explicit opt-in download of fixed, checksum-verified official model weights."""
import hashlib
import os
import tempfile
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / "models"
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
FILES = (
    ("face_detection_yunet", "face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 2*1024*1024),
    ("face_recognition_sface", "face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79", 50*1024*1024),
)
def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def main():
    ROOT.mkdir(exist_ok=True)
    for folder, filename, expected, max_bytes in FILES:
        destination = ROOT / filename
        if destination.is_file() and checksum(destination) == expected:
            print(f"Verified existing {filename}")
            continue
        # A unique file per downloader prevents concurrent setup processes
        # from truncating/unlinking each other's partial files.
        tmp = None
        try:
            size = 0
            with tempfile.NamedTemporaryFile(mode="wb", prefix=filename+".", suffix=".download", dir=ROOT, delete=False) as out:
                tmp = Path(out.name)
                with urllib.request.urlopen(f"{BASE}/{folder}/{filename}", timeout=60) as response:
                    while chunk := response.read(1024*1024):
                        size += len(chunk)
                        if size > max_bytes:
                            raise RuntimeError("Unexpected model size")
                        out.write(chunk)
            if checksum(tmp) != expected:
                raise RuntimeError(f"SHA-256 mismatch for {filename}; not installed")
            os.replace(tmp, destination)
            print(f"Installed checksum-verified {filename}")
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
if __name__ == "__main__":
    main()
