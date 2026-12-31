"""Send a client request to the deployed request desk, signed with your AWS identity.

    python scripts/call_desk.py "My name is Nimal Perera, call me on 077 123 4567. Our checkout is broken."
    python scripts/call_desk.py --drill foundation_model_outage "Please pause our Facebook ads."
    python scripts/call_desk.py --unsigned "Please pause our Facebook ads."      # must be refused
"""

import argparse
import json
import urllib.error
import urllib.request

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

from common import outputs, say


def send(message, drill=None, signed=True, url=None):
    """Return the HTTP status and the JSON answer."""
    url = url or outputs("app")["Url"]
    body = json.dumps({"message": message} | ({"drill": drill} if drill else {})).encode()
    request = AWSRequest("POST", url, {"Content-Type": "application/json"}, body)
    if signed:
        session = boto3.Session()
        SigV4Auth(session.get_credentials(), "execute-api", session.region_name).add_auth(request)
    try:
        with urllib.request.urlopen(urllib.request.Request(  # noqa: S310  (https address from our own stack)
                url, body, dict(request.headers), method="POST"), timeout=35) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("message")
    parser.add_argument("--drill", help="needs deploy_app.py --drills on")
    parser.add_argument("--unsigned", action="store_true")
    args = parser.parse_args()
    status, answer = send(args.message, args.drill, signed=not args.unsigned)
    say(f"HTTP {status}")
    say(json.dumps(answer, indent=2, ensure_ascii=False))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
