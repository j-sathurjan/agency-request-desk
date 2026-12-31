"""Train the routing model and package it. Runs the same way on a laptop and in the SageMaker pipeline.

    python ml/train.py --release good --model-dir build/good

--max-sentences limits how many different sentences per team the model learns from. Zero
means all of them. A small number gives a genuinely weak candidate, which is how the tests
and the demonstration show that the release gate stops a poor model.
"""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

import dataset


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
    """Write model.tar.gz, the one file that SageMaker evaluates, registers and serves."""
    rows, _ = dataset.split(dataset.load(data_path))
    if max_sentences:
        rows = dataset.limit_sentences(rows, max_sentences)
    model = build_model()
    model.fit([row["text"] for row in rows], [row["team"] for row in rows])

    facts = {
        "release": release,
        "data_sha256": dataset.fingerprint(data_path),
        "training_rows": len(rows),
        "training_sentences": len({row["template_id"] for row in rows}),
        "scikit_learn": sklearn.__version__,
    }
    archive = Path(model_dir) / "model.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        joblib.dump(model, Path(folder, "model.joblib"))
        Path(folder, "release.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("model.joblib", "release.json"):
                tar.add(Path(folder, name), arcname=name)
    print("Trained", json.dumps(facts))
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/requests.csv")
    parser.add_argument("--model-dir", default="build/model")
    parser.add_argument("--release", default="local")
    parser.add_argument("--max-sentences", type=int, default=0)
    args = parser.parse_args()
    print("Packaged", train(args.data, args.model_dir, args.release, args.max_sentences))


if __name__ == "__main__":
    main()
