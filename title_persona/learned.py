"""A small text classifier learned from labelled titles.

Used only when the ontology has no keyword for a title. It is naive Bayes over
the title's words and four-letter fragments, so a title it has never seen can
still be placed by a word it shares with ones it has ("Kubernetes Wrangler"
won't work; "Billing Clerk" will, once it has seen other billing titles).
Standard library only.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


def features(text: str) -> list[str]:
    words = text.split()
    grams = [f"#{word[i:i + 4]}" for word in words if len(word) > 4 for i in range(len(word) - 3)]
    return words + grams


class NaiveBayes:
    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing
        self.counts: dict[str, Counter] = defaultdict(Counter)
        self.totals: Counter = Counter()
        self.documents: Counter = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayes":
        if len(texts) != len(labels) or not texts:
            raise ValueError("Give the same number of titles and labels, and at least one.")
        for text, label in zip(texts, labels):
            found = features(text)
            self.counts[label].update(found)
            self.totals[label] += len(found)
            self.documents[label] += 1
            self.vocabulary.update(found)
        return self

    def predict(self, text: str) -> tuple[str, float]:
        """(label, probability). Probability is 0 when no feature of the text was seen in training."""
        known = [f for f in features(text) if f in self.vocabulary]
        if not known:
            return max(self.documents, key=self.documents.get), 0.0
        size, total_documents = len(self.vocabulary), sum(self.documents.values())
        scores = {}
        for label in self.documents:
            score = math.log(self.documents[label] / total_documents)
            for feature in known:
                score += math.log((self.counts[label][feature] + self.smoothing)
                                  / (self.totals[label] + self.smoothing * size))
            scores[label] = score
        top = max(scores.values())
        weights = {label: math.exp(score - top) for label, score in scores.items()}
        best = max(weights, key=weights.get)
        return best, weights[best] / sum(weights.values())
