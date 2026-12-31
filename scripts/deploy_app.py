"""Package the application code and deploy the request desk.

    python scripts/deploy_app.py                # normal use
    python scripts/deploy_app.py --drills on    # also allow the safety drills used in the demonstration
"""

import argparse
import hashlib
import io
import zipfile

from common import CRITERIA, PROJECT, ROOT, aws, deploy_stack, foundation, say


def package():
    """Build the same zip for the same code every time, so an unchanged app is not redeployed."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "app").glob("*.py")):
            entry = zipfile.ZipInfo(path.name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, path.read_bytes().replace(b"\r\n", b"\n"))
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drills", choices=["on", "off"], default="off")
    args = parser.parse_args()
    base = foundation()

    code = package()
    key = f"app/{hashlib.sha256(code).hexdigest()[:12]}.zip"
    aws("s3").put_object(Bucket=base["Bucket"], Key=key, Body=code)
    result = deploy_stack("app", Project=PROJECT, CodeBucket=base["Bucket"], CodeKey=key,
                          ReviewBelow=CRITERIA["manual_review_below_confidence"],
                          RulesFingerprint=hashlib.sha256((ROOT / "infra/app.yaml").read_bytes()).hexdigest()[:12],
                          AllowDrills="true" if args.drills == "on" else "false")
    say(f"Request desk ready at {result['Url']} (drills {args.drills})")


if __name__ == "__main__":
    main()
