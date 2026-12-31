"""Show the trade-off behind "manual_review_below_confidence" in config/release_criteria.json.

    python ml/review_threshold.py

It uses only the training sentences, never the held-out test sentences, plus 30 vague messages
that no team could act on. A higher threshold makes fewer wrong guesses but gives people more to read.
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import dataset
import train

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    rows, _ = dataset.split(dataset.load(DATA / "requests.csv"))
    vague = (DATA / "vague_messages.txt").read_text(encoding="utf-8").splitlines()
    text, team, sentence = (np.array([row[key] for row in rows], dtype=object)
                            for key in ("text", "team", "template_id"))
    confidence, correct, vague_confidence = [], [], []
    for fit, check in StratifiedGroupKFold(4, shuffle=True, random_state=1).split(text, team, sentence):
        model = train.build_model().fit(text[fit], team[fit])
        chances = model.predict_proba(text[check])
        confidence.extend(chances.max(axis=1))
        correct.extend(model.classes_[chances.argmax(axis=1)] == team[check])
        vague_confidence.append(model.predict_proba(vague).max(axis=1))

    confidence, correct = np.array(confidence), np.array(correct)
    vague_confidence = np.mean(vague_confidence, axis=0)
    print("threshold   routed   right when routed   vague messages sent to a person")
    for threshold in (0.45, 0.50, 0.55, 0.60, 0.65):
        routed = confidence >= threshold
        print(f"{threshold:>9.2f}{routed.mean():>9.0%}{correct[routed].mean():>20.0%}"
              f"{(vague_confidence < threshold).mean():>34.0%}")


if __name__ == "__main__":
    main()
