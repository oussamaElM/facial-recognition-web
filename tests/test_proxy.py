"""Local Node proxy regression tests using a deterministic dummy upstream."""
import http.client
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[1]

class NodeCancellationTests(unittest.TestCase):
    def test_client_disconnect_aborts_upstream_and_releases_node_proxy(self):
        started,upstream_closed=threading.Event(),threading.Event()
        counter=[0]
        class Dummy(BaseHTTPRequestHandler):
            protocol_version="HTTP/1.1"
            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                counter[0]+=1
                if counter[0]==1:
                    started.set()
                    ready,_,_=select.select([self.connection],[],[],2)
                    if ready and self.connection.recv(1,socket.MSG_PEEK)==b"":
                        upstream_closed.set()
                    return
                self.send_response(200); self.send_header("Content-Type","application/json")
                self.send_header("Content-Length","2");self.end_headers()
                self.wfile.write(b"{}")
            def log_message(self,*_): pass
        upstream=ThreadingHTTPServer(("127.0.0.1",0),Dummy)
        worker=threading.Thread(target=upstream.serve_forever,daemon=True);worker.start()
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1",0));port=reserve.getsockname()[1]
        node=subprocess.Popen(["node","frontend/server.mjs"],cwd=ROOT,env={**os.environ,"PORT":str(port),"BACKEND_PORT":str(upstream.server_port)},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(60):
                try:
                    with socket.create_connection(("127.0.0.1",port),timeout=.2): break
                except OSError:time.sleep(.05)
            else:self.fail("Node server did not start")
            with socket.create_connection(("127.0.0.1",port),timeout=2) as sock:
                sock.sendall(f"POST /api/verify HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}".encode())
                self.assertTrue(started.wait(2))
            self.assertTrue(upstream_closed.wait(3),"Node retained the upstream connection after client disconnect")
            # The response close handler releases the proxy reservation; the real
            # Python service separately guards inference until actual work ends.
            time.sleep(.1)
            conn=http.client.HTTPConnection("127.0.0.1",port,timeout=3)
            try:
                conn.request("POST","/api/verify",body="{}",headers={"Content-Type":"application/json"})
                response=conn.getresponse();response.read()
                self.assertEqual(response.status,200)
                self.assertEqual(counter[0],2)
            finally:conn.close()
        finally:
            node.terminate();node.wait(timeout=5)
            upstream.shutdown();upstream.server_close();worker.join(timeout=3)
