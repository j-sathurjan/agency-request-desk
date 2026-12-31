"""Helpers shared by the scripts: settings, stack deployment, registry lookups and safe output."""

import json
import os
import re
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import definition  # noqa: F401
import gate  # noqa: F401

PROJECT = os.environ.get("PROJECT", "agency-request-desk")
CRITERIA = json.loads((ROOT / "config/release_criteria.json").read_text(encoding="utf-8"))


class DeployFailed(SystemExit):
    """CloudFormation could not make the change. It has already undone it."""


def aws(service):
    return boto3.client(service)


def hide_account(text):
    """Shorten any 12-digit account number, so logs and screenshots can be shared."""
    return re.sub(r"(?<!\d)\d{8}(\d{4})(?!\d)", r"********\1", str(text))


def say(text=""):
    print(hide_account(text), flush=True)


def summary(markdown):
    """Add to the GitHub Actions run page when there is one."""
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(hide_account(markdown) + "\n")


def outputs(stack):
    """The outputs of one stack of this project, or None when it does not exist."""
    try:
        found = aws("cloudformation").describe_stacks(StackName=f"{PROJECT}-{stack}")["Stacks"][0]
    except ClientError as error:
        if "does not exist" in str(error):
            return None
        raise
    return {item["OutputKey"]: item["OutputValue"] for item in found.get("Outputs", [])}


def foundation():
    return outputs("foundation") or sys.exit("Run scripts/setup_foundation.py first")


def deploy_stack(stack, **parameters):
    """Create or update infra/<stack>.yaml and wait until it is finished."""
    cfn, name = aws("cloudformation"), f"{PROJECT}-{stack}"
    arguments = {
        "StackName": name, "Capabilities": ["CAPABILITY_IAM"],
        "TemplateBody": (ROOT / f"infra/{stack}.yaml").read_text(encoding="utf-8"),
        "Parameters": [{"ParameterKey": k, "ParameterValue": str(v)} for k, v in parameters.items()],
    }
    started = time.time()
    try:
        if outputs(stack) is None:
            stack_id = cfn.create_stack(**arguments, OnFailure="DELETE")["StackId"]
        else:
            stack_id = cfn.update_stack(**arguments)["StackId"]
    except ClientError as error:
        if "No updates are to be performed" in str(error):
            say(f"{name}: already up to date")
            return outputs(stack)
        raise

    status = ""
    while True:
        latest = cfn.describe_stacks(StackName=stack_id)["Stacks"][0]["StackStatus"]
        if latest != status:
            status = latest
            say(f"{name}: {status} ({time.time() - started:.0f}s)")
        if not status.endswith("_IN_PROGRESS"):
            break
        time.sleep(5)
    if status not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
        for event in cfn.describe_stack_events(StackName=stack_id)["StackEvents"]:
            if event["ResourceStatus"].endswith("_FAILED"):
                say(f"  {event['LogicalResourceId']}: {event.get('ResourceStatusReason', '')}")
        raise DeployFailed(f"{name} was not deployed")
    return outputs(stack)


def package_arn(version):
    account = aws("sts").get_caller_identity()["Account"]
    return f"arn:aws:sagemaker:{boto3.Session().region_name}:{account}:model-package/{PROJECT}/{version}"


def registered_versions():
    """Every version in the model registry, newest first."""
    sagemaker = aws("sagemaker")
    pages = sagemaker.get_paginator("list_model_packages").paginate(ModelPackageGroupName=PROJECT)
    return [sagemaker.describe_model_package(ModelPackageName=item["ModelPackageArn"])
            for page in pages for item in page["ModelPackageSummaryList"]]


def release_of(package):
    return package["CustomerMetadataProperties"]["Release"]


def live_package():
    """Follow the endpoint back to the registry version that is really serving requests."""
    sagemaker = aws("sagemaker")
    config = sagemaker.describe_endpoint(EndpointName=PROJECT)["EndpointConfigName"]
    variant = sagemaker.describe_endpoint_config(EndpointConfigName=config)["ProductionVariants"][0]
    model = sagemaker.describe_model(ModelName=variant["ModelName"])
    container = model.get("PrimaryContainer") or model["Containers"][0]
    return sagemaker.describe_model_package(ModelPackageName=container["ModelPackageName"])


def criteria_table(results):
    """Print one line per release criterion and return the same table as Markdown."""
    lines = ["| Criterion | Result | Needs | |", "|---|---|---|---|"]
    for r in results:
        value, verdict = "missing" if r["value"] is None else r["value"], "pass" if r["passed"] else "FAIL"
        say(f"  {r['metric']:<20}{value:>9}  needs {r['minimum']:<6} {verdict}")
        lines.append(f"| {r['metric']} | {value} | {r['minimum']} | {verdict} |")
    return "\n".join(lines)
