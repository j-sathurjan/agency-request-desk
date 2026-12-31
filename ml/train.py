"""Train the routing model. Runs the same way on a laptop and as a SageMaker training job.

    python ml/train.py --release local-v1 --model-dir build/good

--max-sentences limits how many different sentences per team the model learns from. Zero
means all of them. A small number gives a genuinely weak candidate, which is how the tests
and the demonstration show that the release gate stops a poor model.
"""

import argparse
import json
import tarfile
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

import dataset

SAGEMAKER_SETTINGS = Path("/opt/ml/input/config/hyperparameters.json")


def build_model():
    """Word and letter patterns into logistic regression: small, fast on CPU and easy to explain."""
    return Pipeline([
        ("features", FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("classifier", LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced")),
    ])


def train(data_path, model_dir, release, max_sentences=0):
    rows, _ = dataset.split(dataset.load(data_path))
    if max_sentences:
        rows = dataset.limit_sentences(rows, max_sentences)
    model = build_model()
    model.fit([row["text"] for row in rows], [row["team"] for row in rows])

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    facts = {
        "release": release,
        "data_sha256": dataset.fingerprint(data_path),
        "training_rows": len(rows),
        "training_sentences": len({row["template_id"] for row in rows}),
        "scikit_learn": sklearn.__version__,
    }
    (model_dir / "release.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print("Trained", json.dumps(facts))


def package(model_dir):
    """Build model.tar.gz, as SageMaker does after a training job, for local checks."""
    archive = Path(model_dir) / "model.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("model.joblib", "release.json"):
            tar.add(Path(model_dir) / name, arcname=name)
    return archive


def main():
    on_sagemaker = SAGEMAKER_SETTINGS.exists()
    settings = json.loads(SAGEMAKER_SETTINGS.read_text()) if on_sagemaker else {}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="train", choices=["train"])
    parser.add_argument("--data", default="/opt/ml/input/data/train/requests.csv" if on_sagemaker
                        else "data/requests.csv")
    parser.add_argument("--model-dir", default="/opt/ml/model" if on_sagemaker else "build/model")
    parser.add_argument("--release", default=settings.get("release", "local"))
    parser.add_argument("--max-sentences", type=int, default=int(settings.get("max_sentences", 0)))
    args = parser.parse_args()

    train(args.data, args.model_dir, args.release, args.max_sentences)
    if not on_sagemaker:
        print("Packaged", package(args.model_dir))


if __name__ == "__main__":
    main()
