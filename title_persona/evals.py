"""Measure the classifier on labelled titles.

Two numbers per run, department accuracy and level accuracy, plus every miss so
the ontology can be fixed where it is wrong. `cross_validate_fallback` shows
what the learned fallback adds: it hides each fold's titles, hides the keywords
too by using an empty ontology for departments, and asks the fallback alone.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .classifier import TitleClassifier
from .learned import NaiveBayes
from .ontology import tokenize


def load_labelled(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def evaluate(classifier: TitleClassifier, rows: list[dict]) -> dict:
    misses = []
    department_right = level_right = 0
    for row in rows:
        result = classifier.classify(row["title"])
        department_ok = result["department"] == row["department"]
        level_ok = result["level"] == row["level"]
        department_right += department_ok
        level_right += level_ok
        if not (department_ok and level_ok):
            misses.append({"title": row["title"],
                           "department": None if department_ok else (row["department"], result["department"]),
                           "level": None if level_ok else (row["level"], result["level"])})
    return {"titles": len(rows), "department_accuracy": department_right / len(rows),
            "level_accuracy": level_right / len(rows), "misses": misses}


def cross_validate_fallback(rows: list[dict], abbreviations: dict, folds: int = 5) -> float:
    """Department accuracy of the learned fallback alone, on titles held out of its training."""
    right = 0
    for fold in range(folds):
        train = [row for i, row in enumerate(rows) if i % folds != fold]
        test = [row for i, row in enumerate(rows) if i % folds == fold]
        model = NaiveBayes().fit([" ".join(tokenize(r["title"], abbreviations)) for r in train],
                                 [r["department"] for r in train])
        right += sum(model.predict(" ".join(tokenize(r["title"], abbreviations)))[0] == r["department"] for r in test)
    return right / len(rows)


def format_report(report: dict) -> str:
    lines = [f"Titles: {report['titles']}",
             f"Department accuracy: {report['department_accuracy']:.0%}",
             f"Level accuracy:      {report['level_accuracy']:.0%}"]
    for miss in report["misses"]:
        parts = [f"{kind} expected {pair[0]}, got {pair[1]}" for kind, pair in
                 (("department", miss["department"]), ("level", miss["level"])) if pair]
        lines.append(f"  MISS {miss['title']!r}: " + "; ".join(parts))
    return "\n".join(lines)
