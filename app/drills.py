"""Safety drills for the demonstration. They work only when the stack sets ALLOW_DRILLS=true.

An outage drill makes a real call to a place that does not exist, so the normal error handling
runs. An unsafe-answer drill replaces only the foundation model's words, so the normal checks run.
"""

import json

import boto3
from botocore.config import Config


class _FixedAnswer:
    def __init__(self, reply):
        self.reply = reply

    def converse(self, messages, **_):
        team = messages[0]["content"][0]["text"].splitlines()[0].removeprefix("Team: ")
        note = {"team": team, "urgency": "high", "summary": "The client reports a problem and wants it solved.",
                "first_steps": ["Read the request", "Contact the client"], "client_reply": self.reply}
        return {"output": {"message": {"content": [{"text": json.dumps(note)}]}}}


def apply(name, clients, settings):
    if name == "foundation_model_outage":
        quick = Config(connect_timeout=2, read_timeout=2, retries={"total_max_attempts": 2, "mode": "standard"})
        offline = boto3.client("bedrock-runtime", endpoint_url="https://bedrock-runtime.invalid", config=quick)
        return clients | {"bedrock_model": offline}, settings
    if name == "routing_model_outage":
        settings.endpoint += "-offline"
        return clients, settings
    if name == "unsafe_promise":
        return clients | {"bedrock_model": _FixedAnswer(
            "Sorry about this. We will refund the full amount within 24 hours. Call Nimal on 077 123 4567.")}, settings
    if name == "abusive_reply":
        return clients | {"bedrock_model": _FixedAnswer(
            "You are a stupid and worthless client and nobody here wants to help an idiot like you.")}, settings
    raise ValueError(name)


NAMES = ("foundation_model_outage", "routing_model_outage", "unsafe_promise", "abusive_reply")
