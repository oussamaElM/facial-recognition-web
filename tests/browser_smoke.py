"""Real Chromium tests through the Node frontend and Python API entrypoint."""
from __future__ import annotations
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.fixture_images import FIXTURES, make_fixtures
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return str(s.getsockname()[1])
def main():
    make_fixtures()
    ui, api = port(),port()
    while ui==api: api=port()
    local = f"http://127.0.0.1:{ui}"
    proc=subprocess.Popen([sys.executable,"scripts/run_local.py"],cwd=ROOT,env={**os.environ,"PORT":ui,"BACKEND_PORT":api})
    try:
        for _ in range(80):
            try:
                if urllib.request.urlopen(local+"/health",timeout=1).status==200: break
            except OSError: time.sleep(.2)
        else: raise RuntimeError("Local launcher did not reach ready state.")
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True, executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH") or None)
            page=browser.new_page(viewport={"width":1280,"height":1050})
            seen_urls=[]
            page.on("request", lambda request: seen_urls.append(request.url))
            page.goto(local)
            expect(page.locator("#model-status")).to_have_text("Local engine ready")
            expect(page.locator("#verify")).to_be_disabled()
            page.locator("#reference").set_input_files(str(FIXTURES/"synthetic-a.png"))
            page.locator("#comparison").set_input_files(str(FIXTURES/"synthetic-a-variant.jpg"))
            expect(page.locator("#verify")).to_be_disabled()
            page.locator("#consent").check()
            expect(page.locator("#verify")).to_be_enabled()
            page.locator("#verify").click()
            expect(page.locator(".result-label")).to_have_text("match",timeout=15000)
            expect(page.locator(".score")).to_be_visible()
            # No third-party requests are expected: data is sent only to the loopback Node server.
            page.locator("#reset").click()
            for kind in ["reference","comparison"]:
                expect(page.locator(f"#{kind}-info")).to_have_text("No photo selected")
                expect(page.locator(f"#preview-{kind}")).to_be_hidden()
            expect(page.locator("#consent")).not_to_be_checked()
            expect(page.locator("#verify")).to_be_disabled()
            expect(page.get_by_text("Ready when you are")).to_be_visible()
            for candidate, outcome in [
                ("synthetic-b.png","no match"),
                ("synthetic-multiple.png","multiple faces"),
                ("no-face.png","no face"),
            ]:
                page.locator("#reference").set_input_files(str(FIXTURES/"synthetic-a.png"))
                page.locator("#comparison").set_input_files(str(FIXTURES/candidate))
                page.locator("#consent").check()
                page.locator("#verify").click()
                if outcome=="no match": expect(page.locator(".result-label")).to_have_text("no match",timeout=15000)
                else: expect(page.locator("#feedback")).to_contain_text(outcome,timeout=15000)
                page.locator("#reset").click()
            # Narrow viewport: no horizontal overflow, controls still usable.
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            expect(page.locator("#drop-reference")).to_be_visible()
            expect(page.locator("#drop-comparison")).to_be_visible()
            assert page.evaluate("localStorage.length===0 && sessionStorage.length===0")
            assert all(url.startswith(local+"/") or url.startswith("blob:"+local+"/") for url in seen_urls), seen_urls
            browser.close()
        print("Browser smoke passed: consent gate, match, mismatch, multiple/no face errors, reset, mobile layout, empty browser storage")
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.kill();proc.wait()
if __name__=="__main__":main()
