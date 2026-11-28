"""Run the local API and open its served UI once it is reachable."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except (OSError, URLError):
            time.sleep(0.5)
    print(f"Open {url} after the server finishes starting.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        import uvicorn
        from satquery.api import app
    except ImportError as exc:
        print(f"Missing dependency: {exc}\nRun: python -m pip install -r requirements-core.txt", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{args.port}/ui/"
    print(f"SatQuery AI: {url}\nPress Ctrl+C to stop.")
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
