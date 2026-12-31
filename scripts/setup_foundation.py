"""One-time setup: storage, model registry, roles and the connection from GitHub.

    python scripts/setup_foundation.py --repo OWNER/NAME

GitHub signs in with OpenID Connect, so no AWS key is ever stored in GitHub. Needs the GitHub CLI.
"""

import argparse
import json
import shutil
import subprocess

import boto3
from botocore.exceptions import ClientError

from common import PROJECT, aws, deploy_stack, say


def gh(*arguments):
    return subprocess.run([shutil.which("gh"), *arguments], check=True, capture_output=True, text=True).stdout  # noqa: S603


def github_subject(repo):
    """The identity GitHub will send for the main branch. Newer repositories also include id numbers."""
    info = json.loads(gh("api", f"repos/{repo}"))
    custom = json.loads(gh("api", f"repos/{repo}/actions/oidc/customization/sub"))
    owner, name = info["owner"]["login"], info["name"]
    if custom.get("use_immutable_subject", info["created_at"] >= "2026-07-15"):
        owner, name = f"{owner}@{info['owner']['id']}", f"{name}@{info['id']}"
    return f"repo:{owner}/{name}:ref:refs/heads/main"


def someone_else_owns_the_provider():
    """An account can hold one GitHub provider. Reuse it, unless this project's own stack made it."""
    found = aws("iam").list_open_id_connect_providers()["OpenIDConnectProviderList"]
    if not any(item["Arn"].endswith("/token.actions.githubusercontent.com") for item in found):
        return False
    try:
        aws("cloudformation").describe_stack_resource(
            StackName=f"{PROJECT}-foundation", LogicalResourceId="GitHubProvider")
        return False
    except ClientError:
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="GitHub repository, as OWNER/NAME")
    repo = parser.parse_args().repo

    subject = github_subject(repo)
    say(f"GitHub may sign in only as {subject}")
    result = deploy_stack("foundation", Project=PROJECT, GitHubSubject=subject,
                          CreateGitHubProvider="false" if someone_else_owns_the_provider() else "true")

    # The role names are not secret. Storing them as secrets keeps the account number out of the logs.
    gh("variable", "set", "AWS_REGION", "--repo", repo, "--body", boto3.Session().region_name)
    gh("secret", "set", "BUILD_ROLE", "--repo", repo, "--body", result["BuildRole"])
    gh("secret", "set", "DEPLOY_ROLE", "--repo", repo, "--body", result["DeployRole"])
    say(f"{repo} is connected")


if __name__ == "__main__":
    main()
