"""Real Chromium tests through the Node frontend and Python API entrypoint."""
from __future__ import annotations
import os
import io
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright, expect, Error as PlaywrightError
from PIL import Image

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
            assert len(page.locator(".score").inner_text().split(".")[-1]) == 5
            # Navigation/bfcache events must clear previous local biometric state.
            page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide',{persisted:true})); window.dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))")
            expect(page.locator("#reference-info")).to_have_text("No photo selected")
            expect(page.locator("#comparison-info")).to_have_text("No photo selected")
            expect(page.locator("#consent")).not_to_be_checked()
            expect(page.get_by_text("Ready when you are")).to_be_visible()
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
            # Oversized but highly compressible PNG must be rejected in the
            # local preview before any attempt to send it to the backend.
            invalid=io.BytesIO();Image.new("RGB",(4100,100)).save(invalid,format="PNG")
            page.locator("#reference").set_input_files({"name":"oversized.png","mimeType":"image/png","buffer":invalid.getvalue()})
            expect(page.locator("#feedback")).to_contain_text("4096 px")
            page.locator("#comparison").set_input_files(str(FIXTURES/"synthetic-a-variant.jpg"))
            page.locator("#consent").check()
            expect(page.locator("#verify")).to_be_disabled()
            expect(page.locator("#reference-info")).to_have_text("No photo selected")
            page.locator("#reset").click()

            # Hold a fetch in the browser, withdraw consent, and attempt to
            # deliver a late result. An old generation must never restore data.
            held=[]
            def hold(route): held.append(route)
            page.route("**/api/verify",hold)
            page.locator("#reference").set_input_files(str(FIXTURES/"synthetic-a.png"))
            page.locator("#comparison").set_input_files(str(FIXTURES/"synthetic-a-variant.jpg"))
            page.locator("#consent").check()
            expect(page.locator("#verify")).to_be_enabled()
            page.locator("#verify").click()
            for _ in range(50):
                if held: break
                page.wait_for_timeout(30)
            assert held,"No delayed comparison request observed"
            page.locator("#consent").uncheck()
            try:
                held.pop().fulfill(status=200,json={"outcome":"match","cosine_similarity":.9})
            except PlaywrightError:
                pass  # Chromium may already have canceled the held fetch.
            expect(page.locator("#verify")).to_be_disabled()
            expect(page.get_by_text("Ready when you are")).to_be_visible()
            expect(page.locator(".result-label")).to_have_count(0)
            page.unroute("**/api/verify",hold)
            # Explicit renewed consent permits a fresh request, not an automatic resend.
            page.locator("#consent").check()
            expect(page.locator("#verify")).to_be_enabled()
            page.locator("#verify").click()
            expect(page.locator(".result-label")).to_have_text("match",timeout=15000)
            page.locator("#reset").click()

            # The fixed fictional gallery never accepts a user-supplied image.
            page.locator("#mode-gallery").click()
            if (ROOT/"gallery-data/index.json").is_file():
                expect(page.locator("#gallery-setup")).to_contain_text("Local fictional index ready")
                expect(page.locator("#gallery-count")).to_contain_text("4 ENROLLED FICTIONAL IDs")
                expect(page.locator("#pair-mode")).to_be_hidden()
                expect(page.locator("#gallery-mode input[type=file]")).to_have_count(0)
                for token,outcome,candidate in [("variant-a","match","id0000"),("variant-b","match","id0001"),
                        ("variant-c","match","id0005"),("variant-d","match","id0008"),
                        ("challenging","uncertain",None),("held-out","unknown",None)]:
                    page.locator("#gallery-query").select_option(token)
                    expect(page.locator("#gallery-image")).to_be_visible()
                    expect(page.locator("#gallery-lookup")).to_be_disabled()
                    page.locator("#gallery-consent").check()
                    expect(page.locator("#gallery-lookup")).to_be_enabled()
                    page.locator("#gallery-lookup").click()
                    expect(page.locator("#gallery-result .result-label")).to_have_text(outcome,timeout=15000)
                    if candidate:
                        expect(page.locator("#gallery-result h3")).to_contain_text(candidate)
                    else:
                        assert "id000" not in page.locator("#gallery-result").inner_text()
                    page.locator("#gallery-reset").click()
                    expect(page.locator("#gallery-query")).to_have_value("")
                    expect(page.locator("#gallery-image")).to_be_hidden()
                    expect(page.locator("#gallery-consent")).not_to_be_checked()
                # A delayed gallery request contains only consent and the fixed
                # token; a mode switch invalidates its result and all previews.
                held_gallery=[]
                def hold_gallery(route):held_gallery.append(route)
                page.route("**/api/gallery/lookup",hold_gallery)
                page.locator("#gallery-query").select_option("variant-a")
                page.locator("#gallery-consent").check()
                expect(page.locator("#gallery-lookup")).to_be_enabled()
                page.locator("#gallery-lookup").click()
                for _ in range(50):
                    if held_gallery:break
                    page.wait_for_timeout(30)
                assert held_gallery
                assert held_gallery[0].request.post_data_json == {"consent":True,"query":"variant-a"}
                page.locator("#mode-pair").click()
                try:held_gallery.pop().fulfill(status=200,json={"outcome":"gallery_match","fictional_id":"id0000","cosine_similarity":.9,"second_score":.2,"margin":.7})
                except PlaywrightError:pass
                expect(page.locator("#gallery-mode")).to_be_hidden()
                expect(page.locator("#gallery-query")).to_have_value("")
                expect(page.locator("#gallery-consent")).not_to_be_checked()
                expect(page.locator("#gallery-result .result-label")).to_have_count(0)
                page.unroute("**/api/gallery/lookup",hold_gallery)
                page.locator("#mode-gallery").click()
                expect(page.locator("#gallery-setup")).to_contain_text("Local fictional index ready")
                expect(page.locator("#gallery-query")).to_have_value("")
                expect(page.locator("#gallery-lookup")).to_be_disabled()
                print("Gallery browser smoke passed: 4 variant matches, uncertain and held-out unknown, fixed-token-only request, mode switch/cancel")
            else:
                expect(page.locator("#gallery-setup")).to_contain_text("not installed")
                expect(page.locator("#gallery-query")).to_be_disabled()
                expect(page.locator("#gallery-lookup")).to_be_disabled()
            page.locator("#mode-pair").click()

            # Narrow viewport: no horizontal overflow, controls still usable.
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            expect(page.locator("#drop-reference")).to_be_visible()
            expect(page.locator("#drop-comparison")).to_be_visible()
            assert page.evaluate("localStorage.length===0 && sessionStorage.length===0")
            assert all(url.startswith(local+"/") or url.startswith("blob:"+local+"/") for url in seen_urls), seen_urls
            browser.close()
        print("Browser smoke passed: consent gate, match, mismatch, multiple/no face errors, reset, mobile layout, empty browser storage, invalid dimensions, pagehide/BFCache event state clearing, delayed response cancellation")
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.kill();proc.wait()
if __name__=="__main__":main()
