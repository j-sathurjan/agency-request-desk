"""Score a packaged model on the held-out sentences and write evaluation.json.

    python ml/evaluate.py --model build/good/model.tar.gz --report build/good/evaluation.json
"""

import argparse
import json
import tarfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

import dataset


def read_member(archive, name):
    for member in archive.getmembers():
        if member.isfile() and member.name.removeprefix("./") == name:
            return archive.extractfile(member).read()
    raise ValueError(f"{name} is missing from the model archive")


def evaluate(model_path, data_path, review_below):
    with tarfile.open(model_path, "r:gz") as archive:
        model = joblib.load(BytesIO(read_member(archive, "model.joblib")))
        release = json.loads(read_member(archive, "release.json"))

    train_rows, test_rows = dataset.split(dataset.load(data_path))
    truth = [row["team"] for row in test_rows]
    chances = model.predict_proba([row["text"] for row in test_rows])
    predicted = [str(model.classes_[row.argmax()]) for row in chances]

    accuracy = accuracy_score(truth, predicted)
    recalls = dict(zip(dataset.TEAMS, recall_score(truth, predicted, labels=dataset.TEAMS, average=None),
                       strict=True))
    most_common = Counter(row["team"] for row in train_rows).most_common(1)[0][0]
    baseline = truth.count(most_common) / len(truth)
    confident = [(t, p) for t, p, row in zip(truth, predicted, chances, strict=True) if row.max() >= review_below]

    metrics = {
        "test_rows": len(truth),
        "macro_f1": f1_score(truth, predicted, average="macro"),
        "paid_ads_recall": recalls["paid_ads"],
        "lowest_team_recall": min(recalls.values()),
        "lift_over_baseline": accuracy - baseline,
        "accuracy": accuracy,
        "routed_without_review": len(confident) / len(truth),
        "accuracy_when_routed": sum(t == p for t, p in confident) / len(confident) if confident else 0.0,
    }
    return {
        "release": release,
        "test_sentences": len({row["template_id"] for row in test_rows}),
        # SageMaker Model Registry shows this block on the model quality page.
        "multiclass_classification_metrics": {name: {"value": round(float(v), 4)} for name, v in metrics.items()},
        "recall_by_team": {team: round(float(v), 4) for team, v in recalls.items()},
        "confusion_matrix": {"teams": dataset.TEAMS,
                             "rows": confusion_matrix(truth, predicted, labels=dataset.TEAMS).tolist()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data/requests.csv")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--review-below", type=float, default=0.55)
    args = parser.parse_args()

    report = evaluate(args.model, args.data, args.review_below)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["multiclass_classification_metrics"], indent=2))
    print("Requests found per team:", json.dumps(report["recall_by_team"]))


if __name__ == "__main__":
    main()
