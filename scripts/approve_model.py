"""Show the registered versions, or record a person's decision about one of them.

    python scripts/approve_model.py                 # list the versions
    python scripts/approve_model.py 1 --reason "Meets every criterion, errors reviewed"
    python scripts/approve_model.py 2 --reject --reason "Weaker on billing than version 1"

The GitHub workflows have no permission to do this. Only a person can.
"""

import argparse
import json

from common import aws, criteria_table, gate, package_arn, registered_versions, release_of, say


def show_versions():
    say(f"{'version':<9}{'release':<16}{'status':<24}decision")
    for package in registered_versions():
        say(f"{package['ModelPackageVersion']:<9}{release_of(package):<16}{package['ModelApprovalStatus']:<24}"
            f"{package.get('ApprovalDescription', '')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", type=int, nargs="?")
    parser.add_argument("--reason")
    parser.add_argument("--reject", action="store_true")
    args = parser.parse_args()
    if args.version is None:
        return show_versions()
    if not args.reason:
        parser.error("Give a --reason. It stays on the version as part of its history.")

    arn = package_arn(args.version)
    package = aws("sagemaker").describe_model_package(ModelPackageName=arn)
    bucket, key = package["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"].removeprefix("s3://").split("/", 1)
    report = json.loads(aws("s3").get_object(Bucket=bucket, Key=key)["Body"].read())
    say(f"Version {args.version}, release {release_of(package)}")
    criteria_table(gate.decide(report)[1])

    status = "Rejected" if args.reject else "Approved"
    aws("sagemaker").update_model_package(
        ModelPackageArn=arn, ModelApprovalStatus=status, ApprovalDescription=args.reason)
    say(f"Version {args.version} is now {status}: {args.reason}")


if __name__ == "__main__":
    main()
