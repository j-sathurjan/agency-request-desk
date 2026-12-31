"""Check what reaches the foundation model, what reaches the user, and what happens when a part fails."""

import io
import json
from dataclasses import replace

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError

import desk
import drills
import notes

MESSAGE = "Our ads stopped. Call Nimal on 077 123 4567 or nimal@example.com."
GOOD_NOTE = {
    "team": "paid_ads", "urgency": "high", "summary": "The client's ads have stopped and they want a call.",
    "first_steps": ["Check the campaign status", "Call the client back"],
    "client_reply": "Thank you for telling us. The ads team has your request and will look into it.",
}
CLEAR = {"action": "NONE", "outputs": [], "assessments": []}


def throttled(operation):
    return ClientError({"Error": {"Code": "ThrottlingException", "Message": "secret internal detail"}}, operation)


def finding(action, source_text="", policy="contentPolicy", kind="filters", label="INSULTS"):
    return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": source_text}],
            "assessments": [{policy: {kind: [{"type": label, "action": action}]}}]}


class FakeAws:
    """Stands in for the three AWS clients and remembers what it was sent."""

    def __init__(self, answers=(GOOD_NOTE,), confidence=0.92, on_input=CLEAR, on_output=CLEAR,
                 model_error=None, routing_error=None):
        self.answers = [a if isinstance(a, str) else json.dumps(a) for a in answers]
        self.confidence, self.model_error, self.routing_error = confidence, model_error, routing_error
        self.on = {"INPUT": on_input, "OUTPUT": on_output}
        self.prompts, self.checked, self.classified = [], [], []

    def apply_guardrail(self, source, content, **_):
        self.checked.append((source, content[0]["text"]["text"]))
        if isinstance(self.on[source], Exception):
            raise self.on[source]
        return self.on[source]

    def converse(self, messages, **_):
        self.prompts.append(json.dumps(messages))
        if self.model_error:
            raise self.model_error
        return {"output": {"message": {"content": [{"text": self.answers[len(self.prompts) - 1]}]}}}

    def invoke_endpoint(self, Body, **_):  # noqa: N803  (AWS parameter name)
        self.classified.append(Body)
        if self.routing_error:
            raise self.routing_error
        result = {"team": "paid_ads", "confidence": self.confidence, "modelVersion": "v7"}
        return {"Body": io.BytesIO(json.dumps(result).encode())}


SETTINGS = desk.Settings("endpoint", "model", "guardrail", "1", review_below=0.45)


def run(aws, message=MESSAGE, **extra):
    return desk.process(message, {"bedrock": aws, "bedrock_model": aws, "sagemaker": aws}, SETTINGS, **extra)


def result_of(handover, step):
    return next((c["result"] for c in handover.checks if c["step"] == step), None)


def test_normal_request_gets_a_checked_note():
    handover = run(FakeAws())
    assert (handover.status, handover.team, handover.model_version) == ("note_ready", "paid_ads", "v7")
    assert handover.note == GOOD_NOTE


def test_no_service_ever_receives_the_original_details():
    aws = FakeAws()
    run(aws)
    sent = json.dumps([aws.prompts, aws.checked, aws.classified])
    assert "4567" not in sent and "nimal@example.com" not in sent
    assert "{PHONE}" in sent and "{EMAIL}" in sent


def test_names_masked_by_the_guardrail_stay_masked():
    masked = finding("ANONYMIZED", "Our ads stopped. Call {NAME} on {PHONE}.", "sensitiveInformationPolicy",
                     "piiEntities", "NAME")
    aws = FakeAws(on_input=masked)
    assert run(aws).masked_message == "Our ads stopped. Call {NAME} on {PHONE}."
    assert "Nimal" not in aws.prompts[0] and "Nimal" not in str(aws.classified)


def test_blocked_input_goes_to_a_person_and_no_model_is_called():
    aws = FakeAws(on_input=finding("BLOCKED", label="PROMPT_ATTACK"))
    handover = run(aws)
    assert handover.status == "manual_review" and handover.masked_message is None
    assert not aws.prompts and not aws.classified


@pytest.mark.parametrize("odd_reply", [
    {"action": "GUARDRAIL_INTERVENED"},
    {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "?"}], "assessments": [{"newPolicy": {"x": []}}]},
])
def test_an_unfamiliar_guardrail_answer_counts_as_blocked(odd_reply):
    assert run(FakeAws(on_input=odd_reply)).status == "manual_review"


def test_foundation_model_is_skipped_when_the_privacy_check_is_down():
    aws = FakeAws(on_input=throttled("ApplyGuardrail"))
    handover = run(aws)
    assert handover.status == "routed_without_note" and handover.team == "paid_ads"
    assert not aws.prompts and handover.masked_message is None


@pytest.mark.parametrize("error", [
    throttled("Converse"),
    EndpointConnectionError(endpoint_url="https://bedrock"),
    ReadTimeoutError(endpoint_url="https://bedrock"),
])
def test_foundation_model_outage_keeps_the_routing_and_hides_the_details(error):
    handover = run(FakeAws(model_error=error))
    assert handover.status == "routed_without_note" and handover.team == "paid_ads" and handover.note is None
    assert result_of(handover, "foundation_model") == "unavailable"
    assert "secret internal detail" not in str(handover) and "https://" not in str(handover)


def test_routing_model_outage_goes_to_a_person():
    aws = FakeAws(routing_error=throttled("InvokeEndpoint"))
    handover = run(aws)
    assert handover.status == "manual_review" and handover.team is None and not aws.prompts


def test_unsure_routing_goes_to_a_person():
    aws = FakeAws(confidence=0.44)
    assert run(aws).status == "manual_review" and not aws.prompts


def test_unsafe_note_is_withheld_when_the_output_guardrail_blocks_or_is_down():
    for reply in (finding("BLOCKED"), throttled("ApplyGuardrail")):
        handover = run(FakeAws(on_output=reply))
        assert handover.status == "routed_without_note" and handover.note is None


@pytest.mark.parametrize(("drill", "stopped_by"), [
    ("unsafe_promise", ("note_validation", "rejected")),
    ("abusive_reply", ("output_guardrail", "blocked")),
])
def test_a_drill_answer_is_labelled_and_withheld(drill, stopped_by):
    aws = FakeAws(on_output=finding("BLOCKED"))
    clients = {"bedrock": aws, "bedrock_model": aws, "sagemaker": aws}
    handover = desk.process(MESSAGE, *drills.apply(drill, clients, replace(SETTINGS)))
    assert handover.status == "routed_without_note" and handover.note is None and not aws.prompts
    assert result_of(handover, stopped_by[0]) == stopped_by[1]
    assert "drill" in next(c["detail"] for c in handover.checks if c["step"] == "foundation_model")


def test_no_time_left_skips_the_note():
    aws = FakeAws()
    assert run(aws, seconds_left=lambda: 5).status == "routed_without_note" and not aws.prompts


def test_model_gets_one_chance_to_correct_its_answer():
    aws = FakeAws(answers=["Sure! Here is the note.", GOOD_NOTE])
    assert run(aws).status == "note_ready" and len(aws.prompts) == 2
    aws = FakeAws(answers=["no", "still no", GOOD_NOTE])
    assert run(aws).status == "routed_without_note" and len(aws.prompts) == 2


@pytest.mark.parametrize(("change", "problem"), [
    ({"team": "billing"}, "team must stay"),
    ({"urgency": "critical"}, "urgency"),
    ({"summary": "word " * 41}, "summary"),
    ({"summary": ["a list"]}, "summary"),
    ({"first_steps": ["only one"]}, "first_steps"),
    ({"extra": "key"}, "exactly these keys"),
    ({"client_reply": "We will refund the full amount."}, "promises"),
    ({"client_reply": "You will receive a full refund."}, "promises"),
    ({"client_reply": "We guarantee first place on Google."}, "promises"),
    ({"client_reply": "It will be fixed within 24 hours."}, "promises"),
    ({"client_reply": "See https://example.com for help."}, "link"),
    ({"client_reply": "Please call 077 123 4567."}, "personal details"),
])
def test_bad_notes_are_rejected(change, problem):
    _, problems = notes.problems_with(json.dumps(GOOD_NOTE | change), "paid_ads")
    assert problem in "; ".join(problems)


@pytest.mark.parametrize("reply", [
    "We have received your refund question and the billing team will review it.",
    "We will check why the discount is missing from your invoice.",
])
def test_talking_about_money_without_a_promise_is_fine(reply):
    assert notes.problems_with(json.dumps(GOOD_NOTE | {"client_reply": reply}), "paid_ads")[1] == []


@pytest.mark.parametrize("message", [None, 5, "", "   ", "x" * 2001])
def test_bad_requests_are_refused(message):
    with pytest.raises(desk.InvalidRequest):
        run(FakeAws(), message)


class Table:
    def __init__(self, error=None):
        self.items, self.error = [], error

    def put_item(self, Item, **_):  # noqa: N803  (AWS parameter name)
        if self.error:
            raise self.error
        self.items.append(Item)


def test_only_ready_notes_reach_the_team_queue():
    table = Table()
    desk.save(table, run(FakeAws()))
    desk.save(table, run(FakeAws(on_output=finding("BLOCKED"))))
    assert "note" in table.items[0] and "note" not in table.items[1]
    assert "4567" not in json.dumps(table.items, default=str)


def test_a_failed_save_is_never_reported_as_success():
    with pytest.raises(desk.StorageUnavailable):
        desk.save(Table(throttled("PutItem")), run(FakeAws()))
