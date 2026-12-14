"""Minimal headless REST API (stdlib only): /health and /validate.

Run:
    python -m converter.rest_api --host 127.0.0.1 --port 8099

POST /validate with a scene, a list of scenes, or {"scenes": [...]}.
The endpoint runs the deterministic rule validator only (no LLM call).
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .rules import build_violations_message, verify_scene


def validate_scenes(scenes: list[dict]) -> dict:
    rows = []
    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            rows.append(
                {
                    "index": index,
                    "name": "",
                    "blocking": ["invalid_scene"],
                    "soft": [],
                    "message": "Scene must be a JSON object",
                }
            )
            continue
        name = str(scene.get("name", ""))
        positive = str(scene.get("positive", scene.get("prompt", "")))
        negative = str(scene.get("negative", scene.get("negative_prompt", "")))
        violations = verify_scene(
            {"name": name, "positive": positive, "negative": negative},
            positive=positive,
            negative=negative,
        )
        rows.append(
            {
                "index": index,
                "name": name,
                "blocking": [v.value for v in violations.violations],
                "soft": [v.value for v in violations.soft_violations],
                "message": build_violations_message(violations, include_soft=True),
            }
        )
    return {"count": len(rows), "scenes": rows}


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "SDXLPromptStudio/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("", "/health"):
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path.rstrip("/") != "/validate":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            payload = json.loads(raw.decode("utf-8-sig") or "{}")
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return
        if isinstance(payload, list):
            scenes = payload
        elif isinstance(payload, dict) and isinstance(payload.get("scenes"), list):
            scenes = payload["scenes"]
        elif isinstance(payload, dict):
            scenes = [payload]
        else:
            self._send_json(400, {"error": "expected an object or a list"})
            return
        self._send_json(200, validate_scenes(scenes))

    def log_message(self, format, *args):  # noqa: A002
        return


def make_server(host: str = "127.0.0.1", port: int = 8099) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), ApiHandler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server = make_server(args.host, args.port)
    print(f"REST API on http://{args.host}:{args.port} (GET /health, POST /validate)")
    server.serve_forever()


if __name__ == "__main__":
    main()
