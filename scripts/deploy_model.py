"""Release one approved version, prove that it is live, and go back to the previous one if it is not.

    python scripts/deploy_model.py 2      # release version 2
    python scripts/deploy_model.py 1      # roll back: release the earlier approved version again

Releases and rollbacks take the same path, so a rollback is as well tested as a release.
"""

import argparse
import json

from botocore.exceptions import BotoCoreError, ClientError

from common import (
    PROJECT,
    ROOT,
    DeployFailed,
    aws,
    deploy_stack,
    foundation,
    live_package,
    outputs,
    package_arn,
    release_of,
    say,
    summary,
)

GOLDEN = json.loads((ROOT / "data/golden_requests.json").read_text(encoding="utf-8"))["requests"]
MINIMUM_CORRECT = 9


def approved_release(arn):
    """Refuse anything that a person has not approved, before touching the live endpoint."""
    try:
        package = aws("sagemaker").describe_model_package(ModelPackageName=arn)
    except ClientError as error:
        if "does not exist" in str(error):
            raise SystemExit(f"Release blocked: version {arn.rsplit('/', 1)[1]} is not in the registry") from None
        raise
    version, release, status = package["ModelPackageVersion"], release_of(package), package["ModelApprovalStatus"]
    say(f"Version {version} ({release}) is {status}")
    problem = None
    if status != "Approved":
        problem = f"version {version} is {status}, and only approved versions can be deployed"
    elif "@sha256:" not in package["InferenceSpecification"]["Containers"][0]["Image"]:
        problem = "the serving image is not fixed to one exact build"
    if problem:
        summary(f"## Release blocked\n\nNothing was deployed: {problem}.")
        raise SystemExit(f"Release blocked: {problem}")
    return release


def verify(arn, release):
    """The endpoint must run this exact package, name this release and answer known requests correctly."""
    runtime, correct, reported = aws("sagemaker-runtime"), 0, set()
    try:
        package = live_package()
        for request in GOLDEN:
            reply = runtime.invoke_endpoint(EndpointName=PROJECT, ContentType="application/json",
                                            Body=json.dumps({"text": request["text"]}))
            answer = json.loads(reply["Body"].read())
            reported.add(answer["modelVersion"])
            correct += answer["team"] == request["team"]
    except (BotoCoreError, ClientError) as error:
        say(f"Live check failed: {error}")
        return False, correct
    healthy = package["ModelPackageArn"] == arn and reported == {release} and correct >= MINIMUM_CORRECT
    say(f"Live check: registry version {package['ModelPackageVersion']}, endpoint reports {', '.join(reported)}, "
        f"{correct}/{len(GOLDEN)} known requests correct -> {'healthy' if healthy else 'NOT healthy'}")
    return healthy, correct


def put_live(arn, release, role):
    try:
        deploy_stack("serving", Project=PROJECT, ModelPackageArn=arn, Release=release, ServingRole=role)
    except DeployFailed as error:
        say(error)
        return False, 0
    return verify(arn, release)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", type=int, help="number of an approved version in the registry")
    version = parser.parse_args().version

    arn, role = package_arn(version), foundation()["ServingRole"]
    release, before = approved_release(arn), outputs("serving")
    say(f"Live now: {before['Release'] if before else 'nothing'}")
    healthy, correct = put_live(arn, release, role)
    if healthy:
        say(f"Released {release}")
        summary(f"## Released {release}\n\n| Check | Result |\n|---|---|\n| Registry version | {version}, approved |\n"
                f"| Previous release | {before['Release'] if before else 'none'} |\n"
                f"| Endpoint reports | {release} |\n| Known requests correct | {correct} of {len(GOLDEN)} |")
        return 0

    outcome = "there is no earlier release to go back to"
    if before and before["ModelPackageArn"] != arn:
        say(f"Going back to {before['Release']}")
        restored, _ = put_live(before["ModelPackageArn"], before["Release"], role)
        outcome = f"went back to {before['Release']}, {'verified' if restored else 'NOT verified, act now'}"
    say(f"{release} failed: {outcome}")
    summary(f"## {release} was not released\n\nIt failed its live check: {outcome}.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
