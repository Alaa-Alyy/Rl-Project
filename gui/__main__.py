"""Entry point for `python -m gui`: starts the FastAPI server and opens the browser."""
from __future__ import annotations

import threading
import time
import urllib.request
import webbrowser

import uvicorn


def _open_browser_when_ready(url: str) -> None:
    for _ in range(30):
        time.sleep(0.3)
        try:
            urllib.request.urlopen(f"{url}/api/health", timeout=1)
            webbrowser.open(url)
            return
        except Exception:
            pass


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    url = f"http://{host}:{port}"
    print(f"Starting Adaptive Learning XAI GUI at {url}")
    print("Press Ctrl+C to stop the server.")
    threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("gui.backend.app:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
