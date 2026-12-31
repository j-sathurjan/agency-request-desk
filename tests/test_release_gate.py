"""Train real candidates and pass them through the gate taken from the pipeline definition."""

import json

import pytest

import dataset
import definition
import evaluate
import gate
import train
from conftest import ROOT

DATA = ROOT / "data/requests.csv"


def candidate(folder, max_sentences):
    train.train(DATA, folder, "test", max_sentences)
    return evaluate.evaluate(train.package(folder), DATA, review_below=0.45)


@pytest.fixture(scope="module")
def good_report(tmp_path_factory):
    return candidate(tmp_path_factory.mktemp("good"), 0)


def test_good_model_is_registered(good_report):
    steps, _ = gate.decide(good_report)
    assert steps == ["RegisterModel"]


def test_weak_model_is_rejected_and_never_registered(tmp_path):
    steps, results = gate.decide(candidate(tmp_path, max_sentences=8))
    assert steps == ["RejectModel"]
    assert "macro_f1" in {r["metric"] for r in results if not r["passed"]}


@pytest.mark.parametrize("metric", definition.CONFIG["criteria"])
def test_every_criterion_can_stop_a_release_alone(good_report, metric):
    minimum = definition.CONFIG["criteria"][metric]["minimum"]
    for value, expected in [(minimum, "RegisterModel"), (minimum - 0.001, "RejectModel"),
                            (float("nan"), "RejectModel"), (None, "RejectModel"), ("high", "RejectModel")]:
        report = json.loads(json.dumps(good_report))
        report[definition.METRICS][metric]["value"] = value
        assert gate.decide(report)[0] == [expected], value


def test_missing_report_fails_closed():
    assert gate.decide({})[0] == ["RejectModel"]


def test_registered_models_wait_for_a_person():
    pipeline = definition.build("b", "d", "t", "s", "r", "g")
    register = pipeline["Steps"][2]["Arguments"]["IfSteps"][0]
    assert register["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"


def test_thresholds_cannot_be_changed_when_starting_a_run():
    names = {p["Name"] for p in definition.build("b", "d", "t", "s", "r", "g")["Parameters"]}
    assert names == {"Release", "MaxSentences"}


def test_test_sentences_are_never_used_for_training():
    train_rows, test_rows = dataset.split(dataset.load(DATA))
    assert not {r["template_id"] for r in train_rows} & {r["template_id"] for r in test_rows}
