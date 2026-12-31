"""Publish the images and data, update the SageMaker pipeline, run it and report the gate's decision.

    python scripts/build_model.py --release v1
    python scripts/build_model.py --release v2-weak --max-sentences 8     # expected to be rejected

The exit code is 1 when the model is rejected, so a poor model also fails the GitHub workflow.
"""

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
import time

from botocore.exceptions import ClientError

from common import (
    PROJECT,
    ROOT,
    aws,
    criteria_table,
    definition,
    foundation,
    gate,
    registered_versions,
    release_of,
    say,
    summary,
)

DATA = ROOT / "data/requests.csv"


def docker(*arguments, **options):
    subprocess.run([shutil.which("docker"), *arguments], check=True, **options)  # noqa: S603


def publish_images(repository):
    """Return both image references by digest. Unchanged code reuses the images already published."""
    ecr, name = aws("ecr"), repository.split("/", 1)[1]
    files = sorted(p for p in (ROOT / "ml").iterdir() if p.is_file())
    code = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes().replace(b"\r\n", b"\n") for p in files))
    logged_in, references = False, {}
    for target in ("training", "serving"):
        tag = f"{target}-{code.hexdigest()[:12]}"
        for attempt in ("look up", "after publishing"):
            try:
                image = ecr.describe_images(repositoryName=name, imageIds=[{"imageTag": tag}])["imageDetails"][0]
                break
            except ecr.exceptions.ImageNotFoundException:
                if attempt == "after publishing":
                    raise
            if not logged_in:
                token = ecr.get_authorization_token()["authorizationData"][0]["authorizationToken"]
                docker("login", "--username", "AWS", "--password-stdin", repository.split("/")[0],
                       input=base64.b64decode(token).split(b":", 1)[1], stdout=subprocess.DEVNULL)
                logged_in = True
            say(f"Publishing {tag}")
            # SageMaker needs a plain Docker manifest, so extra attestations are switched off.
            docker("buildx", "build", "--quiet", "--platform", "linux/amd64", "--provenance=false", "--sbom=false",
                   "--target", target, "--tag", f"{repository}:{tag}",
                   "--output", "type=registry,oci-mediatypes=false", str(ROOT / "ml"))
        references[target] = f"{repository}@{image['imageDigest']}"
        say(f"Image {tag}")
    return references


def update_pipeline(sagemaker, pipeline, role):
    arguments = {"PipelineName": PROJECT, "PipelineDefinition": json.dumps(pipeline), "RoleArn": role}
    try:
        sagemaker.describe_pipeline(PipelineName=PROJECT)
        sagemaker.update_pipeline(**arguments)
    except ClientError as error:
        if error.response["Error"]["Code"] != "ResourceNotFound":
            raise
        sagemaker.create_pipeline(**arguments)


def follow(sagemaker, execution):
    """Print each step as it changes and return the final state."""
    seen, started = {}, time.time()
    while True:
        status = sagemaker.describe_pipeline_execution(PipelineExecutionArn=execution)["PipelineExecutionStatus"]
        steps = sagemaker.list_pipeline_execution_steps(
            PipelineExecutionArn=execution, SortOrder="Ascending")["PipelineExecutionSteps"]
        for step in steps:
            if seen.get(step["StepName"]) != step["StepStatus"]:
                seen[step["StepName"]] = step["StepStatus"]
                say(f"  {time.time() - started:>4.0f}s  {step['StepName']:<22}{step['StepStatus']}")
        if status not in ("Executing", "Stopping"):
            return status, steps
        time.sleep(10)


def outcome(steps):
    """Say what happened to the model. A technical fault must not look like a rejected model."""
    by_name = {step["StepName"]: step for step in steps}
    if by_name.get("RegisterModel", {}).get("StepStatus") == "Succeeded":
        version = by_name["RegisterModel"]["Metadata"]["RegisterModel"]["Arn"].rsplit("/", 1)[1]
        return f"Registered as version {version}. It now waits for a person to approve it."
    if "RejectModel" in by_name:
        return "Rejected by the release gate. Nothing was registered."
    faults = "; ".join(f"{step['StepName']}: {step['FailureReason']}" for step in steps if "FailureReason" in step)
    return f"The pipeline failed, so nothing was registered. {faults}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", required=True)
    parser.add_argument("--max-sentences", type=int, default=0)
    parser.add_argument("--instance-type", default="ml.t3.medium")
    parser.add_argument("--commit", default="local")
    args = parser.parse_args()
    if len(args.release) > 24 or not re.fullmatch(r"[A-Za-z0-9](-*[A-Za-z0-9])*", args.release):
        parser.error("--release may use up to 24 letters, digits and hyphens")

    base = foundation()
    if args.release in map(release_of, registered_versions()):
        parser.error(f"{args.release} is already registered. A release name always means one model.")
    images = publish_images(base["ImageRepository"])
    data_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    data_key = f"data/{data_hash[:12]}/{DATA.name}"
    aws("s3").upload_file(str(DATA), base["Bucket"], data_key)
    say(f"Data   {data_key}")

    sagemaker = aws("sagemaker")
    update_pipeline(sagemaker, definition.build(
        base["Bucket"], f"s3://{base['Bucket']}/{data_key}", images["training"], images["serving"],
        base["JobRole"], base["Registry"], args.instance_type, args.commit), base["PipelineRole"])
    execution = sagemaker.start_pipeline_execution(
        PipelineName=PROJECT, PipelineExecutionDisplayName=args.release,
        PipelineParameters=[{"Name": "Release", "Value": args.release},
                            {"Name": "MaxSentences", "Value": str(args.max_sentences)}])["PipelineExecutionArn"]
    say(f"Pipeline run {execution}")
    status, steps = follow(sagemaker, execution)

    if not any(step["StepName"] == "EvaluateModel" and step["StepStatus"] == "Succeeded" for step in steps):
        for step in steps:
            say(f"{step['StepName']}: {step.get('FailureReason', step['StepStatus'])}")
        raise SystemExit("The run stopped before the model could be evaluated")
    report = json.loads(aws("s3").get_object(
        Bucket=base["Bucket"], Key=f"evaluations/{execution.rsplit('/', 1)[1]}/evaluation.json")["Body"].read())
    _, results = gate.decide(report)
    say(f"\nRelease criteria for {args.release}")
    table = criteria_table(results)

    say(f"\n{outcome(steps)}")
    summary(f"## Model {args.release}\n\n{table}\n\n**{outcome(steps)}**")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
