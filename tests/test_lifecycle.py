"""Deterministic regression tests for cancellation and ambiguous score boundaries."""
import asyncio
import json
import threading
import unittest
from unittest.mock import patch
from starlette.requests import Request, ClientDisconnect
from backend import app as api

BODY = json.dumps({"consent":True,"reference":"a","comparison":"b"}).encode()

def request(receive=None):
    if receive is None:
        async def receive():
            return {"type":"http.request","body":BODY,"more_body":False}
    return Request({"type":"http","method":"POST","path":"/api/verify","headers":[(b"content-type",b"application/json")]},receive)

async def wait_until_idle():
    async with asyncio.timeout(3):
        while api.app.state.inflight:
            await asyncio.sleep(.01)

class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        api.app.state.engine = object()
        api.app.state.inflight = None

    async def test_cancelled_handler_keeps_reservation_until_actual_worker_ends(self):
        started, release = threading.Event(), threading.Event()
        calls = []
        def slow(data):
            calls.append(data)
            started.set()
            if not release.wait(4):
                raise AssertionError("worker was never released")
            return {"outcome":"match"}
        with patch.object(api,"perform",slow):
            first = asyncio.create_task(api.verify(request()))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait,2))
                self.assertEqual((await api.verify(request())).status_code,429)
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                self.assertEqual((await api.verify(request())).status_code,429)
                self.assertEqual(len(calls),1)  # no queued second pair
            finally:
                release.set()
                if not first.done():
                    first.cancel()
                    try: await first
                    except asyncio.CancelledError: pass
                await wait_until_idle()
            self.assertEqual((await api.verify(request())).status_code,200)
            await wait_until_idle()
            self.assertEqual(len(calls),2)

    async def test_body_timeout_and_disconnect_release_reservation(self):
        async def stalled():
            await asyncio.sleep(1)
            raise AssertionError("timeout should have interrupted the receive")
        with patch.object(api,"BODY_TIMEOUT_SECONDS",.02):
            self.assertEqual((await api.verify(request(stalled))).status_code,408)
        self.assertFalse(api.app.state.inflight)
        async def disconnected(): return {"type":"http.disconnect"}
        self.assertEqual((await api.verify(request(disconnected))).status_code,408)
        self.assertFalse(api.app.state.inflight)
        with patch.object(api,"perform",lambda data: {"outcome":"match"}):
            self.assertEqual((await api.verify(request())).status_code,200)
            await wait_until_idle()

    async def test_reported_score_and_outcome_use_same_rounded_value(self):
        class MockEngine:
            def compare(self,a,b): return .412999,"uncertain"
        api.app.state.engine=MockEngine()
        with patch.object(api,"decode_image",lambda x,label: object()):
            result=await api.verify(request())
        value=json.loads(result.body)
        self.assertEqual(result.status_code,200)
        self.assertEqual(value["cosine_similarity"],.413)
        self.assertEqual(value["outcome"],"match")
        await wait_until_idle()

    async def test_missing_model_does_not_leave_busy_state(self):
        api.app.state.engine=None
        result=await api.verify(request())
        self.assertEqual(result.status_code,503)
        self.assertFalse(api.app.state.inflight)
