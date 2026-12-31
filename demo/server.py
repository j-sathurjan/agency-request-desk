"""A small page for trying the request desk. It runs only on this computer.

    python demo/server.py       # then open http://127.0.0.1:8090

The browser never holds AWS credentials. This server signs each request with your AWS identity.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from call_desk import send
from common import outputs

PORT = 8090


class Page(BaseHTTPRequestHandler):
    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.reply(404, "text/plain", b"Not found")
        self.reply(200, "text/html; charset=utf-8", (HERE / "index.html").read_bytes())

    def do_POST(self):
        # Requests from other websites open in the same browser are refused.
        ours = self.headers.get("Origin") == f"http://127.0.0.1:{PORT}"
        length = int(self.headers.get("Content-Length") or 0)
        if self.path != "/requests" or not ours or length > 20_000:
            return self.reply(403, "application/json", b'{"error": "Refused"}')
        body = json.loads(self.rfile.read(length))
        try:
            status, answer = send(body["message"], body.get("drill"), url=self.server.desk)
        except OSError as error:
            status, answer = 502, {"error": f"The request desk could not be reached ({type(error).__name__})."}
        self.reply(status, "application/json", json.dumps(answer).encode())

    def log_message(self, *_):
        """Client messages stay out of the terminal."""


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Page)
    server.desk = (outputs("app") or sys.exit("Run scripts/deploy_app.py first"))["Url"]
    print(f"Open http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
