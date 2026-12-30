"""Launch both loopback servers; no model or dependency download on startup."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
import signal
import time

ROOT = Path(__file__).resolve().parents[1]
def main():
    frontend_port = os.environ.get("PORT","3000")
    backend_port = os.environ.get("BACKEND_PORT","8000")
    for p in (frontend_port,backend_port):
        if not p.isdigit() or not 1024 <= int(p) <= 65535:
            raise SystemExit("PORT and BACKEND_PORT must be unprivileged port numbers.")
    if frontend_port == backend_port: raise SystemExit("Frontend and backend ports must differ.")
    env = os.environ.copy()
    env.update(PORT=frontend_port,BACKEND_PORT=backend_port)
    procs=[]
    def quit_children(*_):
        for proc in procs:
            if proc.poll() is None: proc.terminate()
    signal.signal(signal.SIGTERM,quit_children)
    try:
        procs.append(subprocess.Popen([sys.executable,"-m","uvicorn","backend.app:app","--host","127.0.0.1","--port",backend_port,"--no-access-log"], cwd=ROOT,env=env))
        procs.append(subprocess.Popen(["node","server.mjs"],cwd=ROOT/"frontend",env=env))
        while all(proc.poll() is None for proc in procs): time.sleep(0.25)
    except KeyboardInterrupt: pass
    finally:
        quit_children()
        for proc in procs:
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
if __name__ == "__main__": main()
