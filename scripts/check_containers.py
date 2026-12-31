"""Run both images the way SageMaker does, without AWS: train, evaluate, apply the gate, serve and ask.

    python scripts/check_containers.py

The jobs get no network, the same as in the pipeline.
"""

import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import CRITERIA, ROOT, criteria_table, gate, say

GOLDEN = json.loads((ROOT / "data/golden_requests.json").read_text(encoding="utf-8"))["requests"]


def docker(*arguments):
    return subprocess.run([shutil.which("docker"), *map(str, arguments)], check=True,  # noqa: S603
                          capture_output=True, text=True, encoding="utf-8").stdout.strip()


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=10) as reply:  # noqa: S310  (our own container)
        return json.loads(reply.read())


def wait_until_ready(address, container):
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{address}/ping", timeout=2) as reply:  # noqa: S310
                return reply.status
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    raise SystemExit("The serving container never became ready:\n" + docker("logs", container))


def main():
    images = {}
    for target in ("training", "serving"):
        images[target] = f"agency-request-desk:{target}"
        docker("buildx", "build", "--quiet", "--load", "--platform", "linux/amd64", "--provenance=false",
               "--target", target, "--tag", images[target], ROOT / "ml")
        say(f"Built {images[target]}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        ml = Path(folder)
        for name in ("input/config", "input/data/train", "model", "processing/model", "processing/report"):
            (ml / name).mkdir(parents=True)
        (ml / "input/config/hyperparameters.json").write_text('{"release": "check", "max_sentences": "0"}')
        shutil.copy(ROOT / "data/requests.csv", ml / "input/data/train")

        say(docker("run", "--rm", "--network", "none", "-v", f"{ml}:/opt/ml", images["training"], "train"))
        with tarfile.open(ml / "processing/model/model.tar.gz", "w:gz") as archive:  # SageMaker does this step
            for path in (ml / "model").iterdir():
                archive.add(path, path.name)
        docker("run", "--rm", "--network", "none", "-v", f"{ml}:/opt/ml", "--entrypoint", "python",
               images["training"], "/opt/program/evaluate.py", "--model", "/opt/ml/processing/model/model.tar.gz",
               "--data", "/opt/ml/input/data/train/requests.csv",
               "--report", "/opt/ml/processing/report/evaluation.json",
               "--review-below", CRITERIA["manual_review_below_confidence"])
        steps, results = gate.decide(json.loads((ml / "processing/report/evaluation.json").read_text()))
        criteria_table(results)
        say(f"Next pipeline step: {', '.join(steps)}")

        container = docker("run", "--rm", "--detach", "--read-only", "--publish", "127.0.0.1::8080",
                           "-v", f"{ml / 'model'}:/opt/ml/model:ro", images["serving"], "serve")
        try:
            address = "http://" + docker("port", container, "8080").splitlines()[0]
            wait_until_ready(address, container)
            answers = [post(f"{address}/invocations", {"text": request["text"]}) for request in GOLDEN]
        finally:
            docker("stop", "--time", 2, container)

    correct = sum(answer["team"] == request["team"] for answer, request in zip(answers, GOLDEN, strict=True))
    say(f"Serving container reports {answers[0]['modelVersion']}, {correct}/{len(GOLDEN)} known requests correct")
    return 0 if steps == ["RegisterModel"] and correct >= 9 and answers[0]["modelVersion"] == "check" else 1


if __name__ == "__main__":
    raise SystemExit(main())
