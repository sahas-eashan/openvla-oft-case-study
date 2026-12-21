"""Private, localhost-only live viewer. Keeps only the latest frame in RAM.

Required at evaluation time: live_inference.py (via live_client.py) POSTs
every status update to ``/update`` on 127.0.0.1:18889 and fails if this server
is not running.  Start it on the GPU host before rollouts, e.g.
``python scripts/live_server.py &``.  It creates ``.runtime/live.token`` (a
random bearer token) on first start.  Frames are never written to disk; the
rollout videos come from the JPEGs live_inference.py saves with --record-dir.

The browser page it serves (``web/live.html|js|css`` in the original project)
is optional and not included in this repository; only ``/update`` is needed.
"""
import base64
import hmac
import json
import os
import secrets
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PORT = 18889


def token_for(root=ROOT):
    runtime = root / ".runtime"
    runtime.mkdir(exist_ok=True, mode=0o700)
    path = runtime / "live.token"
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_urlsafe(32))
    return path.read_text().strip()


class LiveState:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.status = {"phase": "idle", "message": "Waiting for a run", "sequence": 0,
                       "updated_at": time.time(), "recording": False}

    def update(self, payload):
        frame = base64.b64decode(payload.pop("jpeg", ""), validate=True)
        if frame and not frame.startswith(b"\xff\xd8"):
            raise ValueError("Expected a JPEG frame")
        with self.lock:
            if payload.get("clear_frame"):
                self.frame = None
            if frame:
                self.frame = frame
                payload["clear_frame"] = False
            self.status = {**self.status, **payload, "sequence": self.status["sequence"] + 1,
                           "updated_at": time.time(), "recording": False}


def handler_for(state, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log authentication URLs or credentials.

        def authenticated(self, require_bearer=False):
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if not require_bearer and not supplied:
                cookie = SimpleCookie()
                try:
                    cookie.load(self.headers.get("Cookie", ""))
                    supplied = cookie["oft_live"].value if "oft_live" in cookie else ""
                except Exception:
                    supplied = ""
            return hmac.compare_digest(supplied, token)

        def respond(self, code, data=b"", mime="text/plain", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/login":
                supplied = parse_qs(url.query).get("token", [""])[0]
                if not hmac.compare_digest(supplied, token):
                    return self.respond(403, b"Authentication required")
                return self.respond(303, extra={"Location": "/", "Set-Cookie": f"oft_live={token}; HttpOnly; SameSite=Strict; Path=/"})
            if not self.authenticated():
                return self.respond(403, b"Use scripts/connect-live.ps1 to open the authenticated viewer.")
            if url.path == "/status":
                with state.lock:
                    data = json.dumps(state.status).encode()
                return self.respond(200, data, "application/json")
            if url.path == "/frame.jpg":
                with state.lock:
                    frame = state.frame
                return self.respond(200, frame, "image/jpeg") if frame else self.respond(404, b"No frame yet")
            assets = {"/": ("live.html", "text/html; charset=utf-8"),
                      "/live.js": ("live.js", "text/javascript"), "/live.css": ("live.css", "text/css")}
            if url.path in assets:
                filename, mime = assets[url.path]
                return self.respond(200, (ROOT / "web" / filename).read_bytes(), mime)
            self.respond(404, b"Not found")

        def do_POST(self):
            if not self.authenticated(require_bearer=True):
                return self.respond(403, b"Authentication required")
            if self.path != "/update":
                return self.respond(404)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 2 * 1024**2:
                    return self.respond(413)
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object")
                state.update(payload)
            except (ValueError, TypeError):
                return self.respond(400, b"Invalid update")
            self.respond(200, b"ok")
    return Handler


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), handler_for(LiveState(), token_for()))
    print(f"Live viewer listening on 127.0.0.1:{PORT}; frames are not recorded.", flush=True)
    server.serve_forever()
