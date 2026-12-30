"""Fictional adult portrait test material; generated, never collected from people."""
from pathlib import Path
from PIL import Image, ImageEnhance
import cv2
import base64
import io
import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures"
def make_fixtures():
    data = base64.b64decode((Path(__file__).parent/"generated-fixture.b64").read_bytes())
    assert len(data) == 256*256
    values = np.frombuffer(data, dtype=np.uint8)
    pixels = np.empty(len(data)*2, dtype=np.uint8)
    pixels[0::2] = (values >> 4)*17
    pixels[1::2] = (values & 15)*17
    a, b = pixels.reshape(2,256,256)
    FIXTURES.mkdir(exist_ok=True)
    first, second = Image.fromarray(a), Image.fromarray(b)
    first.save(FIXTURES/"synthetic-a.png")
    second.save(FIXTURES/"synthetic-b.png")
    ImageEnhance.Brightness(first).enhance(0.93).save(FIXTURES/"synthetic-a-variant.jpg",quality=86)
    combined = Image.new("L",(512,256)); combined.paste(first,(0,0)); combined.paste(second,(256,0));combined.save(FIXTURES/"synthetic-multiple.png")
    Image.new("RGB",(256,256),(38,50,48)).save(FIXTURES/"no-face.png")
if __name__ == "__main__":
    make_fixtures()
