"""Delete everything this project created in AWS. Copy any evidence you need first.

    python scripts/cleanup.py            # show what would be deleted
    python scripts/cleanup.py --delete   # delete it
"""

import argparse
import time

import boto3
from botocore.exceptions import ClientError

from common import PROJECT, aws, outputs, registered_versions, release_of, say


def delete_stack(stack):
    cfn, name = aws("cloudformation"), f"{PROJECT}-{stack}"
    stack_id = cfn.describe_stacks(StackName=name)["Stacks"][0]["StackId"]
    cfn.delete_stack(StackName=stack_id)
    while (status := cfn.describe_stacks(StackName=stack_id)["Stacks"][0]["StackStatus"]) == "DELETE_IN_PROGRESS":
        time.sleep(5)
    say(f"{name}: {status}")
    if status != "DELETE_COMPLETE":
        raise SystemExit(f"{name} was not deleted. Open it in the CloudFormation console to see why.")


def ignore_missing(action, **arguments):
    try:
        action(**arguments)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("ResourceNotFound", "ResourceNotFoundException"):
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delete", action="store_true")
    really = parser.parse_args().delete

    base = outputs("foundation")
    stacks = [stack for stack in ("studio", "app", "serving", "foundation") if outputs(stack) is not None]
    versions = registered_versions() if base else []
    say(f"Stacks: {', '.join(stacks) or 'none'}")
    say(f"Model versions: {', '.join(release_of(package) for package in versions) or 'none'}")
    say(f"Bucket and all its files: {base['Bucket'] if base else 'none'}")
    if not really:
        say("Nothing was deleted. Add --delete to delete all of this.")
        return

    for stack in ("studio", "app", "serving"):
        if stack in stacks:
            delete_stack(stack)
    ignore_missing(aws("logs").delete_log_group, logGroupName=f"/aws/sagemaker/Endpoints/{PROJECT}")
    if base:
        ignore_missing(aws("sagemaker").delete_pipeline, PipelineName=PROJECT)
        for package in versions:
            aws("sagemaker").delete_model_package(ModelPackageName=package["ModelPackageArn"])
        boto3.resource("s3").Bucket(base["Bucket"]).object_versions.delete()
        delete_stack("foundation")
    say("Everything this project created is gone. Training logs stay in CloudWatch under /aws/sagemaker.")


if __name__ == "__main__":
    main()
