"""Show that the live model is the approved one and that it answers only signed requests.

    python scripts/call_endpoint.py
    python scripts/call_endpoint.py "Our invoice for March is wrong"
"""

import argparse
import json
import urllib.error
import urllib.request

import boto3

from common import PROJECT, aws, live_package, release_of, say

EXAMPLE = "Our Google Ads campaign spent the whole budget by noon and we got no leads."


def without_credentials(text):
    """Send the same request with no AWS signature. The status must be 403."""
    url = f"https://runtime.sagemaker.{boto3.Session().region_name}.amazonaws.com/endpoints/{PROJECT}/invocations"
    request = urllib.request.Request(url, json.dumps({"text": text}).encode(),  # noqa: S310  (fixed https address)
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:  # noqa: S310
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def check(text):
    package = live_package()
    say(f"Live model            registry version {package['ModelPackageVersion']}, release {release_of(package)}, "
        f"{package['ModelApprovalStatus']}")
    say(f"Approval              {package.get('ApprovalDescription', 'none')}")
    say(f"Request               {text}")
    status, body = without_credentials(text)
    say(f"Without credentials   {status} {body}")
    reply = aws("sagemaker-runtime").invoke_endpoint(
        EndpointName=PROJECT, ContentType="application/json", Body=json.dumps({"text": text}))
    answer = json.loads(reply["Body"].read())
    say(f"Signed request        {reply['ResponseMetadata']['HTTPStatusCode']} {json.dumps(answer, indent=2)}")
    if status != 403 or answer["modelVersion"] != release_of(package):
        raise SystemExit("The live check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="?", default=EXAMPLE)
    check(parser.parse_args().text)


if __name__ == "__main__":
    main()
