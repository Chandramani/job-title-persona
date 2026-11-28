"""Predict a contact's role in a purchase from their title and what is being sold.

A title alone doesn't make someone an economic buyer. A VP of Sales holds the
budget for a sales tool and is a bystander for a payroll system. So the
prediction needs a selling context: which department the product serves, which
neighbouring departments it touches, and how big the customer is.

Personas:

- economic_buyer:      holds the budget and gives final approval.
- decision_maker:      chooses which product to buy.
- executive_sponsor:   a senior executive who backs or blesses the purchase.
- champion:            wants it and argues for it internally.
- influencer:          is consulted and can sway the choice.
- technical_evaluator: tests whether it works and fits.
- gatekeeper:          can block or slow it: procurement, legal, security, finance.
- end_user:            will use it.
- not_involved:        no connection to this purchase.

How it works. The classifier gives the department and level. The department is
placed relative to the sale (target, adjacent, control, technical, executive or
other) and the first rule in `persona_rules.json` that fits the relation, level
and company size gives a score for each persona. The rules file is plain data:
edit it, or pass your own, to match how your buyers actually buy.

The scores add up to 1 and rank the personas. They are judgments written into
the rules, not probabilities measured from closed deals.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .classifier import UNKNOWN, TitleClassifier

DEFAULT_RULES = Path(__file__).with_name("persona_rules.json")
PERSONAS = ["economic_buyer", "decision_maker", "executive_sponsor", "champion", "influencer",
            "technical_evaluator", "gatekeeper", "end_user", "not_involved"]


@dataclass
class SellingContext:
    """What is being sold, and to whom. Departments are built-in (canonical) ids."""
    target_departments: list[str]                      # the function the product is for
    adjacent_departments: list[str] = field(default_factory=list)   # functions it also touches
    employees: int | None = None                       # size of the customer; None means unknown


class PersonaPredictor:
    def __init__(self, classifier: TitleClassifier | None = None, rules_path: str | Path | None = None):
        self.classifier = classifier or TitleClassifier()
        self.rules = json.loads(Path(rules_path or DEFAULT_RULES).read_text(encoding="utf-8"))
        for rule in self.rules["rules"]:
            unknown = sorted(set(rule["scores"]) - set(PERSONAS))
            if unknown:
                raise ValueError(f"Rule {rule['name']!r} scores unknown personas: {unknown}")

    def segment(self, employees: int | None) -> str:
        if employees is None:
            return "mid_market"
        for segment in self.rules["segments"]:
            if segment["max_employees"] is None or employees <= segment["max_employees"]:
                return segment["id"]
        return self.rules["segments"][-1]["id"]

    def relation(self, department: str, context: SellingContext) -> str:
        """Where a department stands relative to the sale. Target wins over every other reading."""
        if department in context.target_departments:
            return "target"
        if department == "executive":
            return "executive"
        if department in context.adjacent_departments:
            return "adjacent"
        if department in self.rules["control_departments"]:
            return "control"
        if department in self.rules["technical_departments"]:
            return "technical"
        return "other"

    def _place(self, role: dict, context: SellingContext) -> tuple[str, str]:
        """(department to judge by, relation). A keyword added to a custom department that merges
        several built-in ones has no single built-in department, so each merged one is tried and
        the closest relation to the sale is used."""
        canonical = role["canonical_department"]
        merged = self.classifier.ontology.departments.get(canonical, {}).get("canonical", [])
        candidates = [canonical] + [name for name in merged if name != canonical]
        order = ["target", "executive", "adjacent", "control", "technical", "other"]
        best = min(candidates, key=lambda name: order.index(self.relation(name, context)))
        return best, self.relation(best, context)

    def predict(self, title: str, context: SellingContext) -> dict:
        role = self.classifier.classify(title)
        rank = role["level_rank"]
        segment = self.segment(context.employees)
        department, relation = self._place(role, context)
        if role["canonical_department"] == UNKNOWN:
            department = UNKNOWN
        result = {"title": title, "department": role["department"], "level": role["level"],
                  "relation_to_sale": relation, "segment": segment}
        if department == UNKNOWN:
            scores, rule, why = {"not_involved": 1.0}, "Department unknown", "The title's department could not be read."
        else:
            match = next(r for r in self.rules["rules"] if self._fits(r["when"], relation, department, rank, segment))
            scores, rule, why = match["scores"], match["name"], match["why"]
        total = sum(scores.values())
        likelihoods = {persona: round(scores.get(persona, 0.0) / total, 3) for persona in PERSONAS}
        ranked = sorted(likelihoods, key=likelihoods.get, reverse=True)
        # Confidence in the persona can't exceed confidence in the title reading it rests on.
        confidence = min(role["department_confidence"], role["level_confidence"]) if department != UNKNOWN else 0.0
        result.update(persona=ranked[0], secondary_persona=ranked[1] if likelihoods[ranked[1]] > 0 else None,
                      likelihoods=likelihoods, rule=rule, why=why, title_confidence=round(confidence, 2),
                      is_economic_buyer=likelihoods["economic_buyer"] >= 0.4,
                      is_decision_maker=likelihoods["decision_maker"] >= 0.4)
        return result

    @staticmethod
    def _fits(when: dict, relation: str, department: str, rank: int, segment: str) -> bool:
        return (when.get("relation", relation) == relation
                and (not when.get("departments") or department in when["departments"])
                and when.get("min_rank", 0) <= rank <= when.get("max_rank", 99)
                and (not when.get("segments") or segment in when["segments"]))
