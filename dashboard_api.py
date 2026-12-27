"""Small local API bridge between the dashboard and the existing GraphRAG query service."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from query_service import QueryService  # noqa: E402

HOST = "127.0.0.1"
PORT = 8765


class DashboardHandler(BaseHTTPRequestHandler):
    service: QueryService | None = None

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json({"ok": True})

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/health":
            self._send_json({"ok": True, "service": "GraphRAG", "port": PORT})
            return
        if self.path in {"/", "/index.html"}:
            page = ROOT / "dashboard" / "graphrag_dashboard.html"
            body = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/query":
            self._send_json({"error": "Not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            question = str(payload.get("question", "")).strip()
            if not question:
                self._send_json({"error": "question is required"}, 400)
                return
            if self.service is None:
                raise RuntimeError("QueryService is not initialized")
            response = self.service.query(question)
            self._send_json(asdict(response))
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON"}, 400)
        except Exception as exc:
            print(f"[dashboard_api] query error: {exc}", file=sys.stderr, flush=True)
            self._send_json({"error": "GraphRAG query failed", "detail": str(exc)}, 500)

    def log_message(self, format: str, *args) -> None:
        print(f"[dashboard_api] {format % args}", flush=True)


def main() -> None:
    service = QueryService(verbose=False)
    DashboardHandler.service = service
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print(f"GraphRAG API listening at http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
