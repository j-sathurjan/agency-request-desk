import json
import os
from types import SimpleNamespace

import pytest

os.environ |= {"ENDPOINT_NAME": "e", "MODEL_ID": "m", "GUARDRAIL_ID": "g", "GUARDRAIL_VERSION": "1",
               "REVIEW_BELOW": "0.45", "TABLE_NAME": "t", "AWS_DEFAULT_REGION": "us-east-1"}
import handler

import desk

CONTEXT = SimpleNamespace(aws_request_id="ref-1", get_remaining_time_in_millis=lambda: 30_000)


def call(body, raw=False):
    reply = handler.handle({"body": body if raw else json.dumps(body)}, CONTEXT)
    return reply["statusCode"], json.loads(reply["body"])


@pytest.mark.parametrize("body", ["", "not json", "[]", '{"text": "wrong key"}', '{"message": 5}'])
def test_bad_bodies_get_a_400(body):
    assert call(body, raw=True)[0] == 400


def test_drills_are_off_unless_the_stack_allows_them(monkeypatch):
    assert call({"message": "hi", "drill": "unsafe_promise"})[0] == 400
    monkeypatch.setattr(handler, "DRILLS_ALLOWED", True)
    assert call({"message": "hi", "drill": "made_up"})[0] == 400


def test_an_unplanned_error_shows_a_reference_and_no_details(monkeypatch, capsys):
    def explode(*_):
        raise RuntimeError("password=hunter2")
    monkeypatch.setattr(desk, "process", explode)
    status, body = call({"message": "private text"})
    log = capsys.readouterr().out
    assert status == 500 and body["reference"] == "ref-1"
    assert "hunter2" not in json.dumps(body) + log and "private text" not in log


def test_a_failed_save_gets_a_503(monkeypatch):
    def refuse(*_):
        raise desk.StorageUnavailable("ThrottlingException")
    monkeypatch.setattr(desk, "process", lambda *_: desk.Handover())
    monkeypatch.setattr(desk, "save", refuse)
    status, body = call({"message": "hello"})
    assert status == 503 and "not saved" in body["error"]
