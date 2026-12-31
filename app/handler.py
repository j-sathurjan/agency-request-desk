"""AWS Lambda entry point behind the IAM-protected HTTP API: POST /requests {"message": "..."}"""

import base64
import json
import os
from dataclasses import asdict, replace

import boto3
from botocore.config import Config

import desk
import drills


def _config(read_seconds, attempts):
    return Config(connect_timeout=3, read_timeout=read_seconds,
                  retries={"total_max_attempts": attempts, "mode": "standard"})


SETTINGS = desk.Settings(
    endpoint=os.environ["ENDPOINT_NAME"], model_id=os.environ["MODEL_ID"],
    guardrail_id=os.environ["GUARDRAIL_ID"], guardrail_version=os.environ["GUARDRAIL_VERSION"],
    review_below=float(os.environ["REVIEW_BELOW"]))
CLIENTS = {
    "bedrock": boto3.client("bedrock-runtime", config=_config(4, 2)),
    "bedrock_model": boto3.client("bedrock-runtime", config=_config(8, 2)),
    "sagemaker": boto3.client("sagemaker-runtime", config=_config(18, 1)),
}
TABLE = boto3.resource("dynamodb", config=_config(3, 3)).Table(os.environ["TABLE_NAME"])
DRILLS_ALLOWED = os.environ.get("ALLOW_DRILLS") == "true"


def reply(status, body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body, ensure_ascii=False)}


def read_body(event):
    body = event.get("body") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body)
    try:
        body = json.loads(body)
    except (ValueError, RecursionError):
        raise desk.InvalidRequest("Send a JSON object with a message") from None
    if not isinstance(body, dict) or not set(body) <= {"message", "drill"}:
        raise desk.InvalidRequest("Send a JSON object with a message")
    return body


def handle(event, context):
    log = {"awsRequestId": context.aws_request_id}
    try:
        body, clients, settings = read_body(event), CLIENTS, SETTINGS
        if body.get("drill"):
            if not DRILLS_ALLOWED or body["drill"] not in drills.NAMES:
                raise desk.InvalidRequest("Unknown field: drill")
            clients, settings = drills.apply(body["drill"], CLIENTS, replace(SETTINGS))
            log["drill"] = body["drill"]
        handover = desk.process(body.get("message"), clients, settings,
                                lambda: context.get_remaining_time_in_millis() / 1000)
        desk.save(TABLE, handover)
        log |= {"requestId": handover.request_id, "status": handover.status, "team": handover.team,
                "modelVersion": handover.model_version, "checks": handover.checks}
        return reply(200, asdict(handover))
    except desk.InvalidRequest as error:
        log["status"] = "invalid"
        return reply(400, {"error": str(error)})
    except desk.StorageUnavailable as error:
        log |= {"status": "not_saved", "error": str(error)}
        return reply(503, {"error": "The request was not saved. Please try again."})
    except Exception as error:  # nothing unplanned may leak to the caller
        log |= {"status": "failed", "error": type(error).__name__}
        return reply(500, {"error": "Something went wrong. The request was not saved.",
                           "reference": context.aws_request_id})
    finally:
        print(json.dumps(log))  # never contains the message text
