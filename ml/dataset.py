"""Load the requests and split them by sentence, so test wording is never seen in training."""

import csv
import hashlib
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

TEAMS = ("billing", "content_seo", "design", "paid_ads", "web_support")


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"template_id", "team", "text"} <= rows[0].keys():
        raise ValueError("The data file needs rows with template_id, team and text")
    if {row["team"] for row in rows} != set(TEAMS):
        raise ValueError(f"Every team must appear, and no others: {TEAMS}")
    if any(not row["text"].strip() for row in rows):
        raise ValueError("Every request needs text")
    return rows


def split(rows, seed=42):
    """Hold out a quarter of the sentences. All variants of a sentence stay on one side."""
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    teams = [row["team"] for row in rows]
    sentences = [row["template_id"] for row in rows]
    train, test = next(folds.split(rows, teams, sentences))
    return [rows[i] for i in train], [rows[i] for i in test]


def limit_sentences(rows, per_team):
    """Keep only the first few sentences of each team, with all their variants."""
    keep = set()
    for team in TEAMS:
        keep.update(sorted({row["template_id"] for row in rows if row["team"] == team})[:per_team])
    return [row for row in rows if row["template_id"] in keep]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
