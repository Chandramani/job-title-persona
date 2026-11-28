"""Predict department and job level from a job title.

How a title is read:

1. Normalise. Lowercase, strip punctuation, spell out abbreviations
   ("Sr. VP, Mktg" becomes "senior vice president marketing").
2. Match. Find the ontology's keywords in the title, longest phrase first, and
   never let two matches share a word. "Sales Engineer" matches the phrase
   "sales engineer", so "engineer" can't also pull it towards Engineering.
3. Decide the department. Add up the weights of each department's matches; the
   highest total wins, and the earlier match wins a tie.
4. Decide the level. A keyword marked as an override wins outright ("assistant
   to", "product manager"). Otherwise the most senior match wins ("senior
   director" is a director). A modifier such as "senior" lifts an individual
   contributor one step and changes nothing else.
5. Fall back. If nothing in the ontology matched the department, a classifier
   learned from labelled titles is asked, if one was trained.

Every result carries the words that produced it and a confidence. The
confidence is a rule of thumb about how clear the match was, not a measured
probability.
"""
from __future__ import annotations

from .learned import NaiveBayes
from .ontology import Ontology, Term, tokenize

UNKNOWN = "unknown"


def find_matches(tokens: list[str], terms: list[Term]) -> list[tuple[int, Term]]:
    """Non-overlapping keyword matches as (position, term), longest phrases taking priority."""
    found = []
    for term in terms:
        size = len(term.phrase)
        for start in range(len(tokens) - size + 1):
            if tuple(tokens[start:start + size]) == term.phrase:
                found.append((start, term))
    found.sort(key=lambda match: (-len(match[1].phrase), match[0], -match[1].weight))
    taken: set[int] = set()
    accepted = []
    for start, term in found:
        span = set(range(start, start + len(term.phrase)))
        if not span & taken:
            taken |= span
            accepted.append((start, term))
    return sorted(accepted, key=lambda match: match[0])


class TitleClassifier:
    def __init__(self, ontology: Ontology | None = None):
        self.ontology = ontology or Ontology.default()
        self.fallback: NaiveBayes | None = None

    def fit_fallback(self, titles: list[str], departments: list[str]) -> "TitleClassifier":
        """Learn from labelled titles, for titles the ontology has no keyword for."""
        unknown = sorted(set(departments) - set(self.ontology.departments))
        if unknown:
            raise ValueError(f"Labels that are not departments in this ontology: {unknown}")
        normalised = [" ".join(tokenize(title, self.ontology.abbreviations)) for title in titles]
        self.fallback = NaiveBayes().fit(normalised, departments)
        return self

    def classify(self, title: str) -> dict:
        tokens = tokenize(title or "", self.ontology.abbreviations)
        department = self._department(tokens)
        level = self._level(tokens)
        return {"title": title, "normalized": " ".join(tokens), **department, **level}

    def _department(self, tokens: list[str]) -> dict:
        matches = find_matches(tokens, self.ontology.department_terms + self.ontology.neutral_terms)
        matches = [(position, term) for position, term in matches if term.label]
        totals: dict[str, float] = {}
        first: dict[str, int] = {}
        canonical: dict[str, dict[str, float]] = {}
        for position, term in matches:
            score = term.weight * (1 + 0.25 * (len(term.phrase) - 1))
            totals[term.label] = totals.get(term.label, 0.0) + score
            first.setdefault(term.label, position)
            canonical.setdefault(term.label, {})
            canonical[term.label][term.canonical] = canonical[term.label].get(term.canonical, 0.0) + score
        if not totals:
            return self._department_fallback(tokens)
        ranked = sorted(totals, key=lambda label: (-totals[label], first[label]))
        best, runner_up = ranked[0], (ranked[1] if len(ranked) > 1 else None)
        margin = (totals[best] - totals[runner_up]) / totals[best] if runner_up else 1.0
        return {"department": best, "department_name": self.ontology.departments[best]["name"],
                "canonical_department": max(canonical[best], key=canonical[best].get),
                "department_confidence": round(0.45 + 0.5 * min(1.0, totals[best] / 1.25) * margin, 2),
                "department_source": "ontology",
                "department_evidence": [" ".join(t.phrase) for _, t in matches if t.label == best],
                "department_alternative": runner_up}

    def _department_fallback(self, tokens: list[str]) -> dict:
        result = {"department": UNKNOWN, "department_name": "Unknown", "canonical_department": UNKNOWN,
                  "department_confidence": 0.0, "department_source": "none", "department_evidence": [],
                  "department_alternative": None}
        if self.fallback and tokens:
            label, probability = self.fallback.predict(" ".join(tokens))
            if probability >= 0.5:
                info = self.ontology.departments[label]
                result.update(department=label, department_name=info["name"],
                              canonical_department=info["canonical"][0] if len(info["canonical"]) == 1 else label,
                              department_confidence=round(0.6 * probability, 2), department_source="learned")
        return result

    def _level(self, tokens: list[str]) -> dict:
        matches = [term for _, term in find_matches(tokens, self.ontology.level_terms)]
        overrides = [t for t in matches if t.override]
        modifiers = [t for t in matches if t.modifier]
        plain = [t for t in matches if not t.override and not t.modifier]
        if overrides:
            chosen, confidence = min(overrides, key=lambda t: t.rank), 0.95
        elif plain:
            chosen = max(plain, key=lambda t: (t.rank, len(t.phrase)))
            confidence = 0.95 if len(chosen.phrase) > 1 else 0.85
        else:
            chosen, confidence = None, 0.0
        evidence = [" ".join(chosen.phrase)] if chosen else []
        # "Senior" lifts an individual contributor one step. It doesn't lift a manager or an intern.
        ic_rank = 2
        if modifiers and (chosen is None or chosen.rank == ic_rank):
            lift = max(modifiers, key=lambda t: t.rank)
            evidence = [" ".join(lift.phrase)] + evidence
            chosen, confidence = lift, (0.9 if chosen else 0.75)
        if chosen is None:
            label = self.ontology.default_level
            info = self.ontology.levels[label]
            return {"level": label, "level_name": info["name"], "level_rank": info["rank"],
                    "canonical_level": info["canonical"][0] if len(info["canonical"]) == 1 else label,
                    "level_confidence": 0.4, "level_source": "default", "level_evidence": []}
        info = self.ontology.levels[chosen.label]
        return {"level": chosen.label, "level_name": info["name"], "level_rank": chosen.rank,
                "canonical_level": chosen.canonical, "level_confidence": confidence,
                "level_source": "ontology", "level_evidence": evidence}
