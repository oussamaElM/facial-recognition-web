"""Unit and real-model HTTP tests for local 1:1 verification."""
from __future__ import annotations
import base64
import io
import math
import unittest
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from backend.app import app
from backend.engine import InputError, classify_score, decode_image, MATCH_MIN, NO_MATCH_MAX, decision_score, MAX_IMAGE_BYTES, MAX_PIXELS, MODEL_ROOT, verify_model_files
from tests.fixture_images import FIXTURES, make_fixtures

def b64(name):
    return base64.b64encode((FIXTURES/name).read_bytes()).decode()

def image_b64(size=(256,256),format="PNG"):
    buf = io.BytesIO(); Image.new("RGB", size,(20,30,40)).save(buf,format=format)
    return base64.b64encode(buf.getvalue()).decode()

class EngineUnitTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(classify_score(MATCH_MIN),"match")
        self.assertEqual(classify_score(NO_MATCH_MAX),"no_match")
        self.assertEqual(classify_score((MATCH_MIN+NO_MATCH_MAX)/2),"uncertain")
        self.assertEqual(classify_score(0.99),"match")
        self.assertEqual(classify_score(-0.5),"no_match")
        self.assertEqual(decision_score(0.412999),0.413)
        self.assertEqual(classify_score(0.412999),"match")
        self.assertEqual(classify_score(0.412994),"uncertain")
        self.assertEqual(classify_score(0.313001),"no_match")
        self.assertEqual(classify_score(0.313009),"uncertain")
        for bad in (math.nan,math.inf,-math.inf,2):
            with self.assertRaises(RuntimeError): classify_score(bad)

    def test_model_integrity(self): verify_model_files(MODEL_ROOT)
    def test_invalid_base64(self):
        with self.assertRaisesRegex(InputError,"malformed"):
            decode_image("???","Photo")
    def test_image_signature(self):
        with self.assertRaisesRegex(InputError,"cannot decode"):
            decode_image(base64.b64encode(b"not an image").decode(),"Photo")
    def test_gif_rejected(self):
        with self.assertRaisesRegex(InputError,"single-frame JPEG or PNG"):
            decode_image(image_b64(format="GIF"),"Photo")
    def test_large_dimensions(self):
        with self.assertRaisesRegex(InputError,"4096 px"):
            decode_image(image_b64((4100,100)),"Photo")
    def test_large_image(self):
        with self.assertRaisesRegex(InputError,"6 MiB"):
            decode_image(base64.b64encode(b"x"*(MAX_IMAGE_BYTES+1)).decode(),"Photo")
    def test_palette_transparency_rejected(self):
        image = Image.new("P",(256,256),0); image.putpalette([40,50,60]*256)
        buf = io.BytesIO(); image.save(buf,format="PNG",transparency=0)
        with self.assertRaises(InputError) as caught:
            decode_image(base64.b64encode(buf.getvalue()).decode(),"Photo")
        self.assertEqual(caught.exception.code,"transparent_image")

    def test_jpeg_png(self):
        for fmt in ["JPEG","PNG"]:
            self.assertEqual(decode_image(image_b64(format=fmt),"Photo").shape,(256,256,3))

class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_fixtures()
        cls.manager = TestClient(app)
        cls.client = cls.manager.__enter__()
    @classmethod
    def tearDownClass(cls): cls.manager.__exit__(None,None,None)
    def payload(self, a=None,b=None,consent=True):
        return {"consent":consent,"reference":a or b64("synthetic-a.png"),"comparison":b or b64("synthetic-a-variant.jpg")}
    def test_health(self):
        r=self.client.get("/health")
        self.assertEqual(r.status_code,200); self.assertTrue(r.json()["ready"])
        self.assertEqual(r.headers["cache-control"],"no-store")
    def test_consent_required(self):
        for consent in [False,1,"true",None]:
            r=self.client.post("/api/verify",json=self.payload(consent=consent))
            self.assertEqual(r.status_code,422); self.assertEqual(r.json()["error"],"consent_required")
    def test_no_extra_fields(self):
        r=self.client.post("/api/verify",json={**self.payload(),"name":"not collected"})
        self.assertEqual(r.status_code,422)
    def test_invalid_json(self):
        r=self.client.post("/api/verify",content=b"{ bad",headers={"content-type":"application/json"})
        self.assertEqual(r.status_code,422); self.assertEqual(r.json()["error"],"invalid_json")
    def test_ambiguous_json_rejected(self):
        for invalid in (
            b'{"consent":false,"consent":true,"reference":"a","comparison":"b"}',
            b'{"consent":true,"reference":{"x":1,"x":2},"comparison":"b"}',
            b'{"consent":true,"reference":NaN,"comparison":"b"}',
        ):
            r=self.client.post("/api/verify",content=invalid,headers={"content-type":"application/json"})
            self.assertEqual(r.status_code,422,r.text)
            self.assertEqual(r.json()["error"],"invalid_json")

    def test_content_type(self):
        r=self.client.post("/api/verify",content=b"abc")
        self.assertEqual(r.status_code,415)
    def test_non_image(self):
        r=self.client.post("/api/verify",json=self.payload(a="bad!"))
        self.assertEqual(r.status_code,422); self.assertEqual(r.json()["error"],"invalid_encoding")
    def test_invisible_portrait_rejected(self):
        img = Image.open(FIXTURES/"synthetic-a.png").convert("RGBA")
        img.putalpha(0)
        buf = io.BytesIO();img.save(buf,format="PNG")
        r=self.client.post("/api/verify",json=self.payload(a=base64.b64encode(buf.getvalue()).decode()))
        self.assertEqual(r.status_code,422,r.text); self.assertEqual(r.json()["error"],"transparent_image")
        # The same image with full alpha is legitimately visible and accepted.
        img.putalpha(255); buf=io.BytesIO();img.save(buf,format="PNG")
        r=self.client.post("/api/verify",json=self.payload(a=base64.b64encode(buf.getvalue()).decode()))
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["outcome"],"match")

    def test_no_face(self):
        r=self.client.post("/api/verify",json=self.payload(a=b64("no-face.png")))
        self.assertEqual(r.status_code,422); self.assertEqual(r.json()["error"],"no_face")
    def test_multiple_faces(self):
        r=self.client.post("/api/verify",json=self.payload(a=b64("synthetic-multiple.png")))
        self.assertEqual(r.status_code,422); self.assertEqual(r.json()["error"],"multiple_faces")
    def test_match_on_synthetic_variant(self):
        r=self.client.post("/api/verify",json=self.payload())
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["outcome"],"match",r.text)
        self.assertEqual(set(r.json()),{"outcome","cosine_similarity","thresholds","model","limitations"})
        self.assertEqual(r.headers["cache-control"],"no-store")
    def test_mismatch_on_distinct_synthetic_faces(self):
        r=self.client.post("/api/verify",json=self.payload(b=b64("synthetic-b.png")))
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()["outcome"],"no_match",r.text)
    def test_reject_excess_body(self):
        r=self.client.post("/api/verify",content=b"{}",headers={"content-type":"application/json","content-length":"999999999"})
        self.assertEqual(r.status_code,413)
    def test_pathological_length_rejected(self):
        r=self.client.post("/api/verify",content=b"{}",headers={"content-type":"application/json","content-length":"9"*4400})
        self.assertEqual(r.status_code,413,r.text)
        self.assertEqual(r.json()["error"],"body_too_large")

    def test_host_protection(self):
        r=self.client.get("/health",headers={"host":"untrusted.example"})
        self.assertEqual(r.status_code,400)
if __name__ == "__main__": unittest.main()
