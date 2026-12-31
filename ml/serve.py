"""Serve the routing model with the two routes SageMaker expects: GET /ping and POST /invocations.

Request   {"text": "The contact form on our site is not sending emails."}
Response  {"team": "web_support", "confidence": 0.93, "scores": {...}, "modelVersion": "v1"}
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib

MAX_BODY_BYTES = 16_000
MAX_TEXT_LENGTH = 4_000


class BadRequest(ValueError):
    """The caller sent something the model cannot use. The message is safe to return."""


def predict(model, version, body):
    try:
        text = json.loads(body)["text"]
    except (ValueError, KeyError, TypeError, RecursionError):
        raise BadRequest('Send a JSON object such as {"text": "..."}') from None
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH:
        raise BadRequest(f"text must be 1 to {MAX_TEXT_LENGTH} characters")

    chances = model.predict_proba([text])[0]
    scores = {str(team): round(float(chance), 4) for team, chance in zip(model.classes_, chances, strict=True)}
    team = max(scores, key=scores.get)
    return {"team": team, "confidence": scores[team], "scores": scores, "modelVersion": version}


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(*((200, {"status": "ok"}) if self.path == "/ping" else (404, {"error": "Unknown route"})))

    def do_POST(self):
        if self.path != "/invocations":
            return self.reply(404, {"error": "Unknown route"})
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or not 0 < int(length) <= MAX_BODY_BYTES:
            return self.reply(400, {"error": f"The body must be 1 to {MAX_BODY_BYTES} bytes"})
        try:
            self.reply(200, predict(self.server.model, self.server.version, self.rfile.read(int(length))))
        except BadRequest as error:
            self.reply(400, {"error": str(error)})

    def log_message(self, *args):
        """Log the route and status only. Request text must never reach the logs."""
        print(json.dumps({"route": self.path, "status": args[2] if len(args) > 2 else None}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="serve", choices=["serve"])
    parser.add_argument("--model-dir", type=Path, default=Path("/opt/ml/model"))
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    # joblib can run code while loading, so the model must only come from our own bucket.
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)  # noqa: S104  (SageMaker calls from outside the container)
    server.model = joblib.load(args.model_dir / "model.joblib")
    server.version = json.loads((args.model_dir / "release.json").read_text())["release"]
    predict(server.model, server.version, b'{"text": "warm up"}')
    print(json.dumps({"serving": server.version, "port": args.port}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
