"""The release script against a stand-in for AWS: what may go live, and what happens when it goes wrong."""

import json
from io import BytesIO

import pytest
from botocore.exceptions import ClientError

import build_model
import common
import deploy_model

ARN = "arn:aws:sagemaker:us-east-1:123456789012:model-package/agency-request-desk/{}"
IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/images@sha256:" + "a" * 64


class FakeCloud:
    """Holds a registry and one endpoint. `broken` releases go live but answer badly."""

    def __init__(self, live=None, broken=(), refuses=()):
        self.status = {1: "Approved", 2: "Approved", 3: "PendingManualApproval", 4: "Rejected"}
        self.image, self.live, self.broken, self.refuses, self.history = IMAGE, live, broken, refuses, []

    def client(self, service):
        return self

    def describe_model_package(self, ModelPackageName):
        version = int(ModelPackageName.rsplit("/", 1)[1])
        if version not in self.status:
            raise ClientError({"Error": {"Code": "ValidationException", "Message": "ModelPackage does not exist"}},
                              "DescribeModelPackage")
        return {"ModelPackageArn": ModelPackageName, "ModelPackageVersion": version,
                "ModelApprovalStatus": self.status[version], "CustomerMetadataProperties": {"Release": f"v{version}"},
                "InferenceSpecification": {"Containers": [{"Image": self.image}]}}

    def invoke_endpoint(self, EndpointName, ContentType, Body):
        text = json.loads(Body)["text"]
        team = next(request["team"] for request in deploy_model.GOLDEN if request["text"] == text)
        answer = {"team": "design" if self.live in self.broken else team, "modelVersion": f"v{self.live}"}
        return {"Body": BytesIO(json.dumps(answer).encode())}

    def deploy_stack(self, stack, Project, ModelPackageArn, Release, ServingRole):
        version = int(ModelPackageArn.rsplit("/", 1)[1])
        if version in self.refuses:
            raise common.DeployFailed("serving was not deployed")
        self.live = version
        self.history.append(version)

    def outputs(self, stack):
        if stack == "serving" and self.live:
            return {"ModelPackageArn": ARN.format(self.live), "Release": f"v{self.live}"}
        return None


@pytest.fixture
def release(monkeypatch):
    def run(version, **options):
        cloud = FakeCloud(**options)
        monkeypatch.setattr(deploy_model, "aws", cloud.client)
        monkeypatch.setattr(deploy_model, "deploy_stack", cloud.deploy_stack)
        monkeypatch.setattr(deploy_model, "outputs", cloud.outputs)
        monkeypatch.setattr(deploy_model, "foundation", lambda: {"ServingRole": "role"})
        monkeypatch.setattr(deploy_model, "package_arn", ARN.format)
        monkeypatch.setattr(deploy_model, "live_package", lambda: cloud.describe_model_package(ARN.format(cloud.live)))
        monkeypatch.setattr("sys.argv", ["deploy_model.py", str(version)])
        try:
            return cloud, deploy_model.main()
        except SystemExit as stopped:
            return cloud, stopped
    return run


def test_an_approved_version_goes_live(release):
    cloud, result = release(1)
    assert (cloud.live, result) == (1, 0)


@pytest.mark.parametrize("version", [3, 4])
def test_a_version_nobody_approved_never_reaches_the_endpoint(release, version):
    cloud, stopped = release(version, live=1)
    assert "only approved versions" in str(stopped)
    assert (cloud.live, cloud.history) == (1, [])


def test_a_version_that_does_not_exist_is_refused_clearly(release):
    cloud, stopped = release(9, live=1)
    assert "version 9 is not in the registry" in str(stopped)
    assert (cloud.live, cloud.history) == (1, [])


def test_an_image_that_could_change_later_is_refused(monkeypatch):
    cloud = FakeCloud()
    cloud.image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/images:latest"
    monkeypatch.setattr(deploy_model, "aws", cloud.client)
    with pytest.raises(SystemExit, match="not fixed to one exact build"):
        deploy_model.approved_release(ARN.format(1))


def test_a_release_that_answers_badly_is_replaced_by_the_previous_one(release, capsys):
    cloud, result = release(2, live=1, broken=[2])
    assert (result, cloud.history, cloud.live) == (1, [2, 1], 1)
    assert "went back to v1, verified" in capsys.readouterr().out


def test_a_release_that_cannot_start_leaves_the_previous_one_live(release, capsys):
    cloud, result = release(2, live=1, refuses=[2])
    assert (result, cloud.live) == (1, 1)
    assert "went back to v1, verified" in capsys.readouterr().out


def test_a_rollback_is_a_normal_release_of_an_earlier_version(release):
    cloud, result = release(1, live=2)
    assert (result, cloud.live) == (0, 1)


def test_the_live_check_fails_when_the_endpoint_cannot_be_reached(monkeypatch):
    def unreachable():
        raise ClientError({"Error": {"Code": "ValidationException", "Message": "no endpoint"}}, "DescribeEndpoint")
    monkeypatch.setattr(deploy_model, "aws", FakeCloud().client)
    monkeypatch.setattr(deploy_model, "live_package", unreachable)
    assert deploy_model.verify(ARN.format(1), "v1") == (False, 0)


@pytest.mark.parametrize("name", ["v2; rm -rf", "-v2", "v2-", "a" * 25, ""])
def test_unsafe_release_names_are_refused(monkeypatch, name):
    monkeypatch.setattr("sys.argv", ["build_model.py", f"--release={name}"])
    monkeypatch.setattr(build_model, "foundation", lambda: pytest.fail("must stop before calling AWS"))
    with pytest.raises(SystemExit):
        build_model.main()


def test_a_release_name_cannot_be_used_twice(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["build_model.py", "--release", "v1"])
    monkeypatch.setattr(build_model, "foundation", dict)
    monkeypatch.setattr(build_model, "registered_versions",
                        lambda: [FakeCloud().describe_model_package(ARN.format(1))])
    with pytest.raises(SystemExit):
        build_model.main()
    assert "already registered" in capsys.readouterr().err


@pytest.mark.parametrize("last_step, expected", [
    ({"StepName": "RegisterModel", "StepStatus": "Succeeded", "Metadata": {"RegisterModel": {"Arn": ARN.format(3)}}},
     "Registered as version 3"),
    ({"StepName": "RejectModel", "StepStatus": "Failed", "FailureReason": "not met"}, "Rejected by the release gate"),
    ({"StepName": "RegisterModel", "StepStatus": "Failed", "FailureReason": "not authorized"},
     "The pipeline failed, so nothing was registered. RegisterModel: not authorized"),
])
def test_a_technical_fault_is_not_reported_as_a_rejected_model(last_step, expected):
    steps = [{"StepName": "EvaluateModel", "StepStatus": "Succeeded"}, last_step]
    assert build_model.outcome(steps).startswith(expected)


def test_account_numbers_are_hidden_in_output(capsys):
    common.say(ARN.format(1))
    assert "123456789012" not in capsys.readouterr().out
