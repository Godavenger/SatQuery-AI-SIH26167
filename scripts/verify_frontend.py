"""Browser regression checks for the static console.

Run after installing Playwright and Chromium:
  python -m pip install playwright
  python -m playwright install chromium
  python scripts/verify_frontend.py
Uses Edge when installed on Windows; external imagery is blocked for determinism.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".verification" / "frontend"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(ROOT / "docs"))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    origin = f"http://127.0.0.1:{server.server_port}"
    requests = []
    health_available = [True]
    responses = [
        {"run_id": "run_first", "task": "vqa", "answer": "First answer <img src=x onerror=alert(1)>", "confidence": .8, "model": "Actual model one", "raw": {}, "trace": {"input": "first"}, "report_url": "/report/run_first", "visual_url": "/runs/run_first/visual"},
        {"run_id": "run_second", "task": "vqa", "answer": "Second answer", "confidence": .7, "model": "Actual model two", "raw": {"pct": "invalid metric"}, "trace": {"input": "second"}, "report_url": '/report/run_bad" onmouseover="alert(1)'},
        {"error": "Imagery unavailable"},
        {"run_id": "run_upload", "task": "vqa", "answer": "Uploaded image answer", "confidence": .6, "model": "Spectral RGB", "raw": {}, "trace": {}},
    ]

    def route(request_route):
        url = request_route.request.url
        if url.endswith("/health"):
            request_route.fulfill(status=200 if health_available[0] else 503, json={"status": "ok", "tools": [], "models": {}, "inference_mode": "spectral", "data_available": False})
        elif url.endswith("/query"):
            requests.append(request_route.request.post_data_json)
            payload = responses.pop(0)
            request_route.fulfill(status=503 if "error" in payload else 200,
                                  json={"detail": payload["error"]} if "error" in payload else payload)
        elif "/upload?" in url:
            request_route.fulfill(json={"cached_path": "data/uploads/test.png", "sensor_id": "GENERIC_RGB", "ts": None, "warnings": ["No geographic coordinates"]})
        elif url.startswith(origin):
            request_route.continue_()
        else:
            request_route.abort()

    try:
        with sync_playwright() as p:
            edge = Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe"
            options = {"executable_path": str(edge)} if edge.exists() else {}
            browser = p.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"], **options)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/*", route)
            page.goto(origin, wait_until="domcontentloaded")
            page.wait_for_function("window.__QA && window.__BACKEND_URL", timeout=60000)
            page.wait_for_selector("#splash", state="detached")
            assert page.locator("#misCount").inner_text().strip() == "10"
            assert "Kaziranga Floodplain" in page.locator("#misList").inner_text()
            page.screenshot(path=str(OUT / "globe-1440.png"))
            page.evaluate("__QA.openWorkspace(26.14,91.73,0);setWsTab('ai')")
            for question in ("Is there water?", "Is there forest?"):
                page.locator("#qinput").fill(question)
                page.locator("#askButton").click()
                page.wait_for_function("!aiBusy")
            answers = page.locator(".aiOut").all_text_contents()
            assert "First answer" in answers[0] and "Second answer" in answers[1], answers
            assert page.locator(".aiOut img[src=x]").count() == 0
            assert "Actual model two" in page.locator("#aiDonutL").inner_text()
            assert page.locator('a[href*="run_bad"]').count() == 0
            assert page.locator('a[href$="/runs/run_first/visual"]').count() == 1
            page.get_by_role("button", name="Trace JSON").first.click()
            assert '"input": "first"' in page.locator(".ai-trace").inner_text()
            assert page.locator(".ai-trace").is_visible()
            page.locator("#qinput").fill("Will this fail?")
            page.locator("#askButton").click()
            page.wait_for_function("!aiBusy")
            assert "Analysis failed" in page.locator(".aiOut").last.inner_text()
            assert page.locator("#qinput").input_value() == "Will this fail?"
            assert page.locator('[data-mode="demo"]').count() == 0
            assert page.evaluate("S.sess.q") == 2
            page.locator("#imageUpload").set_input_files({"name": "test.png", "mimeType": "image/png", "buffer": b"mock upload"})
            page.wait_for_function("!aiBusy && uploadedImage")
            page.locator("#qinput").fill("Is this vegetation?")
            page.locator("#askButton").click()
            page.wait_for_function("!aiBusy")
            assert requests[-1]["benchmark_path"] is True
            assert requests[-1]["explanation_method"] == "box"
            assert "params" not in requests[-1]
            assert requests[-1]["profile_ids"] == ["GENERIC_RGB"]
            assert requests[-1]["tile_paths"] == ["data/uploads/test.png"]
            assert "site_id" not in requests[-1]
            assert page.locator("#wsBoxes .ws-box").count() == 0
            dossier_html = page.locator("#wtab-dossier").inner_html()
            for stale in ("LLaVA-RS", "DINO-RS", "ChangeFormer", "RemoteCLIP", "S1+S2 UNet"):
                assert stale not in dossier_html, f"Stale model label in Dossier: {stale}"
            for width, height in ((1440, 900), (768, 1024), (390, 844)):
                page.set_viewport_size({"width": width, "height": height})
                page.locator("#qinput").scroll_into_view_if_needed()
                page.screenshot(path=str(OUT / f"workspace-{width}.png"))
                bounds = page.locator("#askButton").bounding_box()
                assert bounds and bounds["x"] >= 0 and bounds["x"] + bounds["width"] <= width
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.evaluate("""() => {
              window.__fetchBeforeCancel=window.fetch;
              window.fetch=(url,options)=>String(url).endsWith('/query')
                ?new Promise(resolve=>window.__resolveCancelled=resolve)
                :window.__fetchBeforeCancel(url,options);
              document.getElementById('qinput').value='Pending query';
              window.__cancelledQueryPromise=ask();
            }""")
            page.wait_for_function("typeof window.__resolveCancelled === 'function'")
            page.keyboard.press("Escape")
            assert not page.locator("#wsModal").is_visible()
            page.evaluate("__QA.openWorkspace(28.6,77.2,1);setWsTab('ai')")
            page.evaluate("""async () => {
              window.__resolveCancelled(new Response(JSON.stringify({answer:'Stale answer',confidence:.9,task:'vqa'}),{status:200}));
              await window.__cancelledQueryPromise;
              window.fetch=window.__fetchBeforeCancel;
            }""")
            assert page.locator("#chat .msg").count() == 0
            page.locator("#qinput").focus()
            page.keyboard.press("Escape")
            assert not page.locator("#wsModal").is_visible()
            page.locator("#hbIns").click()
            assert page.locator("#insModal").is_visible()
            ins_text = page.locator("#insBody").inner_text()
            assert "1/5" in ins_text and "capability agents exercised" in ins_text, ins_text
            for stale in ("LLaVA-RS", "DINO-RS", "ChangeFormer", "RemoteCLIP", "S1+S2 UNet"):
                assert stale not in ins_text, f"Stale model label in Insights: {stale}"
            page.keyboard.press("Escape")
            assert not page.locator("#insModal").is_visible()
            health_available[0] = False
            offline = browser.new_page(viewport={"width": 390, "height": 844})
            offline.route("**/*", route)
            offline.goto(origin, wait_until="domcontentloaded")
            offline.wait_for_function("window.__QA && !backendConnecting", timeout=60000)
            offline.evaluate("__QA.openWorkspace(26.14,91.73,0);setWsTab('ai')")
            offline.locator("#qinput").fill("Is there water?")
            offline.locator("#askButton").click()
            assert "illustrative demo" in offline.locator(".msg.assistant").inner_text().lower()
            assert offline.evaluate("S.sess.q") == 0
            assert len(requests) == 4
            offline.close()
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    print(json.dumps({"passed": True, "queries": len(requests), "screenshots": str(OUT)}))


if __name__ == "__main__":
    main()
