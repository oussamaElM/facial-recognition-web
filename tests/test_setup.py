"""Regression tests for safe model download and launcher process failure."""
import hashlib
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from scripts import download_models as dl

ROOT = Path(__file__).resolve().parents[1]

class ModelDownloaderTests(unittest.TestCase):
    def test_concurrent_install_no_temp_file_collision(self):
        raw=b"example verified test model"
        barrier=threading.Barrier(2)
        class Response(io.BytesIO):
            def read(self,n=-1):
                if self.tell()==0: barrier.wait(timeout=5)
                return super().read(n)
        with tempfile.TemporaryDirectory() as scratch:
            dest=Path(scratch); errors=[]
            def run():
                try: dl.main()
                except Exception as failure: errors.append(failure)
            with patch.object(dl,"ROOT",dest), patch.object(dl,"FILES",(("folder","model.onnx",hashlib.sha256(raw).hexdigest(),99),)),patch.object(dl.urllib.request,"urlopen",side_effect=lambda *a,**kw:Response(raw)):
                workers=[threading.Thread(target=run) for _ in range(2)]
                for thread in workers: thread.start()
                for thread in workers: thread.join(6)
                self.assertTrue(all(not thread.is_alive() for thread in workers))
            self.assertEqual(errors,[])
            self.assertEqual((dest/"model.onnx").read_bytes(),raw)
            self.assertEqual(list(dest.glob("*.download")),[])

    def test_failed_checksum_or_size_preserves_previous_file_and_cleans_temp(self):
        for data,limit in ((b"bad",100),(b"oversized",2)):
            with tempfile.TemporaryDirectory() as scratch:
                dest=Path(scratch);old=dest/"model.onnx";old.write_bytes(b"existing file")
                with patch.object(dl,"ROOT",dest),patch.object(dl,"FILES",(("folder","model.onnx",hashlib.sha256(b"good").hexdigest(),limit),)),patch.object(dl.urllib.request,"urlopen",return_value=io.BytesIO(data)):
                    with self.assertRaises(RuntimeError):dl.main()
                self.assertEqual(old.read_bytes(),b"existing file")
                self.assertEqual(list(dest.glob("*.download")),[])

class LauncherTests(unittest.TestCase):
    def test_port_collision_returns_failure_and_stops_sibling(self):
        with socket.socket() as held:
            held.bind(("127.0.0.1",0));held.listen()
            ui=held.getsockname()[1]
            with socket.socket() as available:
                available.bind(("127.0.0.1",0));api=available.getsockname()[1]
            result=subprocess.run([sys.executable,"scripts/run_local.py"],cwd=ROOT,env={**os.environ,"PORT":str(ui),"BACKEND_PORT":str(api)},capture_output=True,timeout=15)
            self.assertNotEqual(result.returncode,0)
            self.assertIn(b"EADDRINUSE",result.stderr)
            # If the other child were orphaned this bind would fail.
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                check.bind(("127.0.0.1",api))
