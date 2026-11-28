"""Optional, dependency-free preview server. Run ``python demo/server.py``.

Serves the real frontend at http://localhost:8000. The legacy /api/query stub
is explicitly simulated; start satquery.api on port 7860 for real inference.
"""

from __future__ import annotations

import argparse
import http.server
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs"
MAX_BODY_BYTES = 64 * 1024


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, status, payload):
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path != "/api/query":
            self._json(404, {"detail": "Endpoint not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= MAX_BODY_BYTES:
                self._json(413, {"detail": "Request body exceeds size limit"})
                return
            body = json.loads(self.rfile.read(length) or b"{}")
            query = body.get("query", "")
            if not isinstance(query, str) or not 1 <= len(query.strip()) <= 4000:
                raise ValueError("query must be a nonempty string of at most 4000 characters")
        except (ValueError, AttributeError) as exc:
            self._json(422, {"detail": str(exc)})
            return

        q = query.lower()
        if any(word in q for word in ("increased", "decreased", "unchanged")):
            task = "change-qa"
        elif "changed" in q or "between" in q:
            task = "change"
        elif "together" in q or "fuse" in q:
            task = "fuse"
        elif "highlight" in q or "locate" in q:
            task = "ground"
        elif "describe" in q or "land-cover" in q:
            task = "describe"
        else:
            task = "vqa"
        self._json(200, {
            "task": task, "model": "demo-stub", "simulated": True,
            "answer": "Preview only. Start the FastAPI backend to analyse real imagery.",
            "confidence": 0.0, "abstained": True,
            "trace": {"simulated": True, "steps": []},
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"SatQuery preview at http://localhost:{args.port} (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
