"""Offline gallery unit tests and real-model tests against the optional fixed sample."""
import asyncio
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from starlette.requests import Request
import numpy as np
from backend import app as api
from backend.engine import FaceEngine
from backend.gallery import (
    GalleryIndex, GALLERY_DIR, INDEX_LIMIT, QUERIES, REFERENCES, REVISION, rank,
    normalized_vector, read_limited, check_asset,
)
from scripts import setup_gallery as setup

def basis(idx):
    vec=np.zeros(128);vec[idx]=1
    return vec

class RankingTests(unittest.TestCase):
    def test_top_two_unknown_uncertain_and_match(self):
        gallery=(("id0000",basis(0)),("id0001",basis(1)),("id0005",basis(2)))
        found=rank(basis(0),gallery)
        self.assertEqual(found["outcome"],"gallery_match")
        self.assertEqual(found["fictional_id"],"id0000")
        self.assertEqual(found["margin"],1)
        unknown=rank(basis(7),gallery)
        self.assertEqual(unknown["outcome"],"unknown")
        self.assertIsNone(unknown["fictional_id"])
        # High top score with a tie must not identify a candidate.
        ambiguous=rank((basis(0)+basis(1))/np.sqrt(2),gallery)
        self.assertGreaterEqual(ambiguous["cosine_similarity"],.6)
        self.assertEqual(ambiguous["outcome"],"uncertain")
        self.assertIsNone(ambiguous["fictional_id"])
        self.assertEqual(ambiguous["margin"],0)
        gray=rank(.5*basis(0)+np.sqrt(.75)*basis(8),gallery)
        self.assertEqual(gray["outcome"],"uncertain")
        self.assertIsNone(gray["fictional_id"])
    def test_vector_validation_and_duplicate_reference_id(self):
        for bad in ([0.0]*128,[1.0], [1.0]+[float("nan")]*127, [True]+[0.0]*127, [2.0]+[0.0]*127):
            with self.assertRaises(ValueError):normalized_vector(bad)
        with self.assertRaises(ValueError):rank(basis(0),(("id0000",basis(0)),("id0000",basis(1))))
    def test_size_limit_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);file=root/"large";file.write_bytes(b"a"*(INDEX_LIMIT+1))
            with self.assertRaises(ValueError):read_limited(file,INDEX_LIMIT)
            symlink=root/"link";symlink.symlink_to(file)
            with self.assertRaises(ValueError):read_limited(symlink,INDEX_LIMIT)
        with self.assertRaises(ValueError):check_asset(b"not pinned",QUERIES[0])

class RangeDownloadTests(unittest.TestCase):
    def response(self,status=206,content_range=None,content=b"abc"):
        class Response(io.BytesIO):
            def __init__(self):
                super().__init__(content);self.status=status
                self.url="https://us.aws.cdn.hf.co/pinned"
                self.headers={"Content-Range":content_range or f"bytes 10-12/{setup.SHARD_SIZE}",
                              "Content-Length":"3"}
        return Response()

    def test_exact_range_and_no_full_file_fallback(self):
        reader=setup.BoundedRangeReader();reader.seek(10)
        with patch.object(setup.urllib.request,"urlopen",return_value=self.response()) as open_call:
            self.assertEqual(reader.read(3),b"abc")
            self.assertEqual(reader.transferred,3)
            self.assertEqual(open_call.call_args.args[0].get_header("Range"),"bytes=10-12")
        reader.seek(10)
        response=self.response(status=200)
        with patch.object(setup.urllib.request,"urlopen",return_value=response):
            with self.assertRaises(OSError):reader.read(3)
        self.assertTrue(response.closed)
    def test_budget_and_wrong_range(self):
        reader=setup.BoundedRangeReader();reader.transferred=setup.MAX_TOTAL_BYTES
        with patch.object(setup.urllib.request,"urlopen") as call:
            with self.assertRaises(OSError):reader.read(1)
            call.assert_not_called()
        with self.assertRaises(OSError):reader.seek(setup.SHARD_SIZE+1)
        reader=setup.BoundedRangeReader();reader.seek(10)
        with patch.object(setup.urllib.request,"urlopen",return_value=self.response(content_range="wrong")):
            with self.assertRaises(OSError):reader.read(3)

class SharedReservationTests(unittest.IsolatedAsyncioTestCase):
    def request(self,payload):
        async def receive():return {"type":"http.request","body":json.dumps(payload).encode(),"more_body":False}
        return Request({"type":"http","method":"POST","path":"/","headers":[(b"content-type",b"application/json")]},receive)
    async def test_verify_and_gallery_share_busy_reservation(self):
        api.app.state.engine=object();api.app.state.gallery=object();api.app.state.inflight=None
        started,release=threading.Event(),threading.Event()
        def slow(data):
            started.set();release.wait(4);return {"outcome":"gallery_match"}
        with patch.object(api,"perform_gallery",slow):
            task=asyncio.create_task(api.gallery_lookup(self.request({"consent":True,"query":"variant-a"})))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait,2))
                pair=self.request({"consent":True,"reference":"a","comparison":"b"})
                self.assertEqual((await api.verify(pair)).status_code,429)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):await task
                self.assertEqual((await api.verify(self.request({"consent":True,"reference":"a","comparison":"b"}))).status_code,429)
            finally:
                release.set()
                async with asyncio.timeout(3):
                    while api.app.state.inflight: await asyncio.sleep(.01)

    async def test_unavailable_gallery_does_not_accept_arbitrary_lookup(self):
        api.app.state.engine=object();api.app.state.gallery=None;api.app.state.inflight=None
        result=await api.gallery_lookup(self.request({"consent":True,"query":"variant-a"}))
        self.assertEqual(result.status_code,503)
        self.assertFalse(api.app.state.inflight)
        result=await api.gallery_lookup(self.request({"consent":True,"query":"variant-a","reference":"a"}))
        self.assertEqual(result.status_code,422)

@unittest.skipUnless((GALLERY_DIR/"index.json").is_file(),"Optional fictional gallery not installed. Run setup_gallery.py --download-public.")
class InstalledGalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manager=TestClient(api.app)
        cls.client=cls.manager.__enter__()
    @classmethod
    def tearDownClass(cls):cls.manager.__exit__(None,None,None)

    def test_verified_gallery_metadata_and_fixed_assets(self):
        response=self.client.get("/api/gallery")
        self.assertEqual(response.status_code,200,response.text)
        data=response.json()
        self.assertEqual(data["reference_count"],4);self.assertEqual(len(data["queries"]),6)
        self.assertEqual(data["revision"],REVISION)
        for spec in QUERIES:
            r=self.client.get("/api/gallery/query/"+spec.token)
            self.assertEqual(r.status_code,200)
            self.assertIn(r.headers["content-type"],["image/png","image/jpeg"])
            self.assertEqual(r.headers["cache-control"],"no-store")
            self.assertEqual(hashlib.sha256(r.content).hexdigest(),spec.sha256)
        self.assertEqual(self.client.get("/api/gallery/query/ref-person").status_code,404)
    def test_four_actual_variants_and_holdout_unknown_uncertain(self):
        cases={"variant-a":("gallery_match","id0000"),"variant-b":("gallery_match","id0001"),
               "variant-c":("gallery_match","id0005"),"variant-d":("gallery_match","id0008"),
               "challenging":("uncertain",None),"held-out":("unknown",None)}
        for token,expected in cases.items():
            r=self.client.post("/api/gallery/lookup",json={"consent":True,"query":token})
            self.assertEqual(r.status_code,200,r.text)
            d=r.json()
            self.assertEqual((d["outcome"],d["fictional_id"]),expected,r.text)
            self.assertEqual(d["reference_count"],4);self.assertGreaterEqual(d["cosine_similarity"],d["second_score"])
            self.assertEqual(d["margin"],round(d["cosine_similarity"]-d["second_score"],5))
            self.assertEqual(r.headers["cache-control"],"no-store")
    def test_gallery_rejects_arbitrary_inputs_and_no_consent(self):
        invalid=({"consent":False,"query":"variant-a"},{"consent":True,"query":"someone"},
                 {"consent":True,"query":"https://example.invalid/a.png"},
                 {"consent":True,"query":"../../reference-a.img"},{"consent":True,"query":{"image":"abc"}},
                 {"consent":True,"query":"variant-a","image":"abc"})
        for case in invalid:
            r=self.client.post("/api/gallery/lookup",json=case)
            self.assertEqual(r.status_code,422,r.text)
        r=self.client.post("/api/gallery/lookup",json={"consent":True,"query":"x"*5000})
        self.assertEqual(r.status_code,413)
    def test_modified_index_vector_identity_and_asset_rejected(self):
        engine=FaceEngine()
        for change in ("vector","identity","asset","duplicate"):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/"gallery";shutil.copytree(GALLERY_DIR,root)
                file=root/"index.json";doc=json.loads(file.read_text())
                if change=="vector":
                    doc["references"][0]["embedding"]=[-x for x in doc["references"][0]["embedding"]]
                    file.write_text(json.dumps(doc))
                elif change=="identity":
                    doc["references"][0]["identity"]="arbitrary-person"
                    file.write_text(json.dumps(doc))
                elif change=="asset":
                    (root/REFERENCES[0].filename).write_bytes(b"not pinned")
                else:
                    file.write_text('{"schema_version":0,'+file.read_text()[1:])
                with self.assertRaises(ValueError,msg=change):
                    GalleryIndex.load(engine,root)
