"""Create the optional view-only Studio workspace and print a private link that works for five minutes.

    python scripts/open_studio.py

Use it to look at the pipeline graph and the model registry. It cannot change or approve anything.
"""

from common import PROJECT, aws, deploy_stack, foundation


def link():
    studio = deploy_stack("studio", Project=PROJECT, Bucket=foundation()["Bucket"])
    return aws("sagemaker").create_presigned_domain_url(
        DomainId=studio["Domain"], UserProfileName=studio["Profile"],
        SessionExpirationDurationInSeconds=3600, ExpiresInSeconds=300)["AuthorizedUrl"]


if __name__ == "__main__":
    print(link())
