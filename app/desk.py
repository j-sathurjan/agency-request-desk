"""Turn one client request into a routed handover, and stay safe when any part fails.

    message -> mask locally -> guardrail (input) -> routing model -> foundation model
            -> validate the note -> guardrail (output) -> save -> reply

A request always ends in one of three states:
    note_ready            routed, with a note that passed every check
    routed_without_note   routed, but the note was unavailable or unsafe, so it was withheld
    manual_review         a person must choose the team
"""

import json
import time
import uuid
from dataclasses import dataclass, field

from botocore.exceptions import BotoCoreError, ClientError

import guardrail
import notes
import privacy

AWS_ERRORS = (BotoCoreError, ClientError)
TEAMS = {"billing", "content_seo", "design", "paid_ads", "web_support"}
MAX_MESSAGE_LENGTH = 2_000
KEEP_DAYS = 7


class InvalidRequest(ValueError):
    """The caller's mistake. The message is safe to show."""


class StorageUnavailable(Exception):
    """The handover could not be saved, so the caller must not believe that it was."""


@dataclass
class Settings:
    endpoint: str
    model_id: str
    guardrail_id: str
    guardrail_version: str
    review_below: float


@dataclass
class Handover:
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "manual_review"
    team: str | None = None
    confidence: float | None = None
    model_version: str | None = None
    masked_message: str | None = None
    note: dict | None = None
    checks: list = field(default_factory=list)

    def record(self, step, result, detail=""):
        self.checks.append({"step": step, "result": result, "detail": detail})


def error_code(error):
    """A short code for logs and users. The full AWS message can name internal resources."""
    return error.response["Error"]["Code"] if isinstance(error, ClientError) else type(error).__name__


def classify(client, endpoint, text):
    reply = client.invoke_endpoint(
        EndpointName=endpoint, ContentType="application/json", Body=json.dumps({"text": text}))
    result = json.loads(reply["Body"].read())
    confidence = result.get("confidence")
    if result.get("team") not in TEAMS or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("The routing model returned an unexpected answer")
    return result["team"], float(confidence), str(result.get("modelVersion", "unknown"))


def process(message, clients, settings, seconds_left=lambda: 30):
    if not isinstance(message, str) or not message.strip():
        raise InvalidRequest("message must be text")
    if len(message) > MAX_MESSAGE_LENGTH:
        raise InvalidRequest(f"message must be at most {MAX_MESSAGE_LENGTH} characters")
    handover = Handover()

    # 1. Mask what we can recognise ourselves. From here on, nothing uses the original text.
    text, found = privacy.mask(message.strip())
    handover.record("local_masking", "masked" if found else "clear", ", ".join(sorted(found)))

    # 2. The guardrail masks names and addresses, and stops abuse and prompt attacks.
    cleared_for_model = False
    try:
        verdict = guardrail.check(clients["bedrock"], settings.guardrail_id, settings.guardrail_version, text, "INPUT")
        if not verdict.allowed:
            handover.record("input_guardrail", "blocked", ", ".join(verdict.findings))
            return handover
        text, cleared_for_model = verdict.text, True
        handover.masked_message = text
        handover.record("input_guardrail", "masked" if verdict.findings else "clear", ", ".join(verdict.findings))
    except AWS_ERRORS as error:
        handover.record("input_guardrail", "unavailable", error_code(error))

    # 3. Our own model chooses the team. If it is down or unsure, a person decides.
    try:
        team, handover.confidence, handover.model_version = classify(clients["sagemaker"], settings.endpoint, text)
    except (*AWS_ERRORS, ValueError) as error:
        handover.record("routing_model", "unavailable", error_code(error))
        return handover
    if handover.confidence < settings.review_below:
        handover.record("routing_model", "unsure", f"best guess {team}")
        return handover
    handover.team, handover.status = team, "routed_without_note"
    handover.record("routing_model", "routed", team)

    # 4. The foundation model only sees text that the guardrail has cleared.
    if not cleared_for_model:
        handover.record("foundation_model", "skipped", "privacy check unavailable")
        return handover
    if seconds_left() < 12:
        handover.record("foundation_model", "skipped", "not enough time left")
        return handover
    try:
        note = notes.write(clients["bedrock_model"], settings.model_id, team, text)
        handover.record("foundation_model", "answered", settings.model_id)
        handover.record("note_validation", "passed")
    except AWS_ERRORS as error:
        handover.record("foundation_model", "unavailable", error_code(error))
        return handover
    except notes.NoteRejected as error:
        handover.record("foundation_model", "answered", settings.model_id)
        handover.record("note_validation", "rejected", "; ".join(error.problems))
        return handover

    # 5. The finished note must pass the guardrail too. If that check is down, the note is withheld.
    try:
        verdict = guardrail.check(clients["bedrock"], settings.guardrail_id, settings.guardrail_version,
                                  json.dumps(note, ensure_ascii=False), "OUTPUT")
    except AWS_ERRORS as error:
        handover.record("output_guardrail", "unavailable", error_code(error))
        return handover
    if not verdict.allowed or verdict.findings:
        handover.record("output_guardrail", "blocked", ", ".join(verdict.findings))
        return handover
    handover.record("output_guardrail", "clear")
    handover.note, handover.status = note, "note_ready"
    return handover


def save(table, handover, now=time.time):
    """Write to the queue the teams work from. A withheld note is never part of the record."""
    item = {
        "requestId": handover.request_id,
        "status": handover.status,
        "team": handover.team or "unassigned",
        "createdAt": int(now()),
        "expiresAt": int(now()) + KEEP_DAYS * 86_400,
        "checks": json.dumps(handover.checks),
    }
    if handover.masked_message:
        item["maskedMessage"] = handover.masked_message
    if handover.confidence is not None:
        item |= {"confidence": str(handover.confidence), "modelVersion": handover.model_version}
    if handover.status == "note_ready":
        item["note"] = json.dumps(handover.note, ensure_ascii=False)
    try:
        table.put_item(Item=item, ConditionExpression="attribute_not_exists(requestId)")
    except AWS_ERRORS as error:
        raise StorageUnavailable(error_code(error)) from error
