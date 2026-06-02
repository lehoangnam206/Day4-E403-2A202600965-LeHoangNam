from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
UI_DIR = ROOT_DIR / "ui"

for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.agent.graph import run_agent  # noqa: E402


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def _read_products() -> list[dict]:
    return json.loads((ROOT_DIR / "data" / "products.json").read_text(encoding="utf-8"))


class OrderDeskHandler(BaseHTTPRequestHandler):
    server_version = "OrderDeskUI/1.0"

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.client_address[0]} - {format % args}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: object) -> None:
        self._send(status, _json_bytes(payload), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/products":
            self._send_json(200, {"products": _read_products()})
            return

        if parsed.path in {"/", "/index.html"}:
            target = UI_DIR / "index.html"
        elif parsed.path in {"/app.js", "/styles.css"}:
            target = UI_DIR / parsed.path.lstrip("/")
        else:
            self._send_json(404, {"error": "Not found"})
            return

        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send(200, target.read_bytes(), content_type)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size).decode("utf-8") or "{}")
            query = str(payload.get("query", "")).strip()
            provider = str(payload.get("provider", "google") or "google")
            model_name = payload.get("model_name") or None
            today = str(payload.get("today", "2026-06-01") or "2026-06-01")
            if not query:
                self._send_json(400, {"error": "Query is required"})
                return

            result = run_agent(query, provider=provider, model_name=model_name, today=today)
            self._send_json(200, result.model_dump())
        except Exception as exc:
            self._send_json(500, {"error": type(exc).__name__, "detail": str(exc)})


def serve(host: str, port: int) -> None:
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), OrderDeskHandler)
        except OSError:
            continue
        print(f"OrderDesk UI running at http://{host}:{candidate}")
        httpd.serve_forever()
    raise SystemExit(f"No open port found from {port} to {port + 19}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OrderDesk local UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
