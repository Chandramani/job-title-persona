"""The ontology: which departments and job levels exist, and the words that signal each.

The classifier contains no department or level names. Everything it knows comes
from an ontology, so supplying a different one changes the predictions without
touching code. `Ontology.default()` loads the built-in one. `Ontology.load(path)`
reads yours, in one of two modes:

- "extend" (the default): start from the built-in ontology and apply your changes.
- "replace": start empty. Only what you list exists.

In either mode an entry can say `"inherits": ["sales", "marketing"]` to absorb
built-in entries: it takes over their keywords, and they stop being separate
labels. That is how a company's own taxonomy ("Revenue", "Technology", "G&A") is
laid over the built-in one in a few lines.

Each keyword remembers the built-in label it came from, called its canonical
label. The classifier reports both, so anything built on top (the persona
predictor) keeps working whatever labels you choose.

File format:

    {"mode": "extend",
     "abbreviations": {"gtm": "go to market"},
     "departments": [{"id": "revenue", "name": "Revenue", "inherits": ["sales", "marketing"],
                      "keywords": ["growth", {"term": "partnerships", "weight": 1.5}],
                      "remove_keywords": ["community"]}],
     "remove_departments": ["design"],
     "levels": [{"id": "leadership", "name": "Leadership", "inherits": ["c_level", "vp"]}],
     "remove_levels": [],
     "default_level": "staff",
     "ignore_for_department": ["vice president"]}

"ignore_for_department" lists phrases that say nothing about the department but
contain a word that would ("vice president" contains "president").

A keyword you assign to a label is taken away from any other label that had it,
so your file always wins over the built-in one.

A keyword is a word or phrase, or an object with "term" and any of:
"weight" (departments: how strongly it counts, default 1), "override" (levels:
wins over any other match, such as "assistant to"), "modifier" (levels: only
raises an individual contributor to senior, such as "senior"), "rank" (levels:
the seniority of this keyword, when it differs from the level it is filed under).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("default_ontology.json")


@dataclass(frozen=True)
class Term:
    phrase: tuple[str, ...]
    label: str            # the label in this ontology
    canonical: str        # the built-in label it came from (the same as label if it is new)
    weight: float = 1.0
    override: bool = False
    modifier: bool = False
    rank: int = 0         # levels only: seniority of the canonical level


def tokenize(text: str, abbreviations: dict[str, str] | None = None) -> list[str]:
    """Lowercase words with punctuation removed and abbreviations spelled out."""
    abbreviations = abbreviations or {}
    words = []
    for raw in re.sub(r"[,/|()\[\]:;]|\s[-–—]\s", " ", text.lower()).split():
        raw = raw.strip(".'\"")
        if raw in abbreviations:
            words += abbreviations[raw].split()
            continue
        for part in re.split(r"[-–—.]", raw.replace("&", " and ").replace("'s", "")):
            for word in part.split():
                words += abbreviations[word].split() if word in abbreviations else [word]
    return [w for w in words if w]


class Ontology:
    def __init__(self) -> None:
        self.abbreviations: dict[str, str] = {}
        self.departments: dict[str, dict] = {}   # id -> {"name", "canonical": [built-in ids]}
        self.levels: dict[str, dict] = {}        # id -> {"name", "rank", "canonical": [built-in ids]}
        self.department_terms: list[Term] = []
        self.level_terms: list[Term] = []
        self.neutral_terms: list[Term] = []     # phrases that must not count towards any department
        self.default_level = "ic"

    @classmethod
    def default(cls) -> "Ontology":
        return cls._build(json.loads(DEFAULT_PATH.read_text(encoding="utf-8")), base=None)

    @classmethod
    def load(cls, path: str | Path) -> "Ontology":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict) -> "Ontology":
        mode = data.get("mode", "extend")
        if mode not in ("extend", "replace"):
            raise ValueError('mode must be "extend" or "replace"')
        return cls._build(data, base=cls.default(), replace=mode == "replace")

    @classmethod
    def _build(cls, data: dict, base: "Ontology | None", replace: bool = False) -> "Ontology":
        self = cls()
        if base:
            self.abbreviations = dict(base.abbreviations)
            self.default_level = base.default_level
            self.neutral_terms = list(base.neutral_terms)
            if not replace:
                self.departments = {k: dict(v) for k, v in base.departments.items()}
                self.levels = {k: dict(v) for k, v in base.levels.items()}
                self.department_terms, self.level_terms = list(base.department_terms), list(base.level_terms)
        self.abbreviations.update({k.lower(): v.lower() for k, v in data.get("abbreviations", {}).items()})
        for phrase in data.get("ignore_for_department", []):
            self.neutral_terms.append(Term(tuple(tokenize(phrase, self.abbreviations)), "", "", 0.0))
        self._apply("departments", data, base)
        self._apply("levels", data, base)
        for kind, terms_name in (("departments", "department_terms"), ("levels", "level_terms")):
            for removed in data.get(f"remove_{kind}", []):
                getattr(self, kind).pop(removed, None)
                setattr(self, terms_name, [t for t in getattr(self, terms_name) if t.label != removed])
        if "default_level" in data:
            self.default_level = data["default_level"]
        if self.default_level not in self.levels:
            holders = [k for k, v in self.levels.items() if self.default_level in v["canonical"]]
            if not holders:
                raise ValueError(f"default_level {self.default_level!r} is not one of the levels")
            self.default_level = holders[0]
        if not self.departments or not self.levels:
            raise ValueError("An ontology needs at least one department and one level.")
        return self

    def _apply(self, kind: str, data: dict, base: "Ontology | None") -> None:
        labels: dict[str, dict] = getattr(self, kind)
        terms_name = "department_terms" if kind == "departments" else "level_terms"
        terms: list[Term] = getattr(self, terms_name)
        base_labels = getattr(base, kind) if base else {}
        base_terms = getattr(base, terms_name) if base else []
        for entry in data.get(kind, []):
            label = entry["id"]
            inherits = entry.get("inherits", [])
            unknown = [name for name in inherits if name not in base_labels]
            if unknown:
                raise ValueError(f"{label!r} inherits unknown built-in {kind}: {unknown}")
            existing = labels.get(label, {})
            canonical = list(dict.fromkeys(existing.get("canonical", []) + inherits)) or [label]
            info = {"name": entry.get("name", existing.get("name", label)), "canonical": canonical}
            if kind == "levels":
                ranks = [base_labels[name]["rank"] for name in inherits]
                rank = entry.get("rank", existing.get("rank", max(ranks) if ranks else None))
                if rank is None:
                    raise ValueError(f"Level {label!r} needs a rank, or must inherit a built-in level")
                info["rank"] = rank
            for absorbed in inherits:                      # absorbed labels stop existing by themselves
                if absorbed != label:
                    labels.pop(absorbed, None)
                    terms[:] = [t for t in terms if t.label != absorbed]
                terms += [Term(t.phrase, label, t.canonical, t.weight, t.override, t.modifier, t.rank)
                          for t in base_terms if t.label == absorbed and absorbed != label]
            labels[label] = info
            for keyword in entry.get("keywords", []):
                spec = {"term": keyword} if isinstance(keyword, str) else keyword
                phrase = tuple(tokenize(spec["term"], self.abbreviations))
                if not phrase:
                    continue
                # Your file wins: a phrase you assign is taken away from wherever the built-in
                # ontology had it. Inside the built-in file a phrase may sit in two places, and
                # the heavier weight wins.
                terms[:] = [t for t in terms if not (t.phrase == phrase and (base is not None or t.label == label))]
                terms.append(Term(phrase, label, canonical[0] if len(canonical) == 1 else label,
                                  float(spec.get("weight", 1.0)), bool(spec.get("override", False)),
                                  bool(spec.get("modifier", False)), int(spec.get("rank", info.get("rank", 0)))))
            dropped = {tuple(tokenize(k, self.abbreviations)) for k in entry.get("remove_keywords", [])}
            if dropped:
                terms[:] = [t for t in terms if not (t.label == label and t.phrase in dropped)]

    def describe(self) -> str:
        lines = ["Departments:"]
        lines += [f"  {key}: {value['name']}" for key, value in self.departments.items()]
        lines.append("Levels (highest rank first):")
        lines += [f"  {key}: {value['name']} (rank {value['rank']})"
                  for key, value in sorted(self.levels.items(), key=lambda item: -item[1]["rank"])]
        return "\n".join(lines)
