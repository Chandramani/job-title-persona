"""Command line.

    python -m title_persona classify "Sr. VP, Marketing"
    python -m title_persona classify "Sr. VP, Marketing" --ontology examples/custom_ontology.json
    python -m title_persona persona "VP of Sales" --sells-to sales --also-touches revenue_operations --employees 800
    python -m title_persona batch contacts.csv --sells-to sales --employees 800 --out scored.csv
    python -m title_persona evaluate examples/labelled_titles.csv
    python -m title_persona ontology --ontology examples/custom_ontology.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from .classifier import TitleClassifier
from .evals import evaluate, format_report, load_labelled
from .ontology import Ontology
from .persona import PersonaPredictor, SellingContext


def _context(args) -> SellingContext:
    return SellingContext(args.sells_to, args.also_touches or [], args.employees)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m title_persona", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, text: str, selling: bool = False):
        command = commands.add_parser(name, help=text)
        command.add_argument("--ontology", help="your ontology file; the built-in one is used without it")
        if selling:
            command.add_argument("--sells-to", nargs="+", required=True, metavar="DEPARTMENT",
                                 help="built-in department ids the product is for, such as: sales")
            command.add_argument("--also-touches", nargs="*", metavar="DEPARTMENT",
                                 help="built-in department ids the product also affects")
            command.add_argument("--employees", type=int, help="size of the customer company")
            command.add_argument("--rules", help="your persona rules file")
        return command

    add("classify", "department and level for one title").add_argument("title")
    add("persona", "sales persona for one title", selling=True).add_argument("title")
    batch = add("batch", "score a CSV of contacts", selling=True)
    batch.add_argument("csv")
    batch.add_argument("--title-column", default="title")
    batch.add_argument("--out", required=True)
    add("evaluate", "accuracy on a labelled CSV of title, department, level").add_argument("csv")
    add("ontology", "list the departments and levels in use")
    args = parser.parse_args(argv)

    try:
        ontology = Ontology.load(args.ontology) if args.ontology else Ontology.default()
        classifier = TitleClassifier(ontology)
        if args.command == "ontology":
            print(ontology.describe())
        elif args.command == "classify":
            print(json.dumps(classifier.classify(args.title), indent=2))
        elif args.command == "evaluate":
            print(format_report(evaluate(classifier, load_labelled(args.csv))))
        elif args.command == "persona":
            predictor = PersonaPredictor(classifier, args.rules)
            print(json.dumps(predictor.predict(args.title, _context(args)), indent=2))
        else:
            predictor, context = PersonaPredictor(classifier, args.rules), _context(args)
            with open(args.csv, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if rows and args.title_column not in rows[0]:
                raise ValueError(f"No column named {args.title_column!r} in {args.csv}")
            fields = list(rows[0]) if rows else [args.title_column]
            added = ["department", "level", "persona", "persona_likelihood", "secondary_persona",
                     "economic_buyer_likelihood", "decision_maker_likelihood", "title_confidence"]
            with open(args.out, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields + [a for a in added if a not in fields])
                writer.writeheader()
                for row in rows:
                    result = predictor.predict(row[args.title_column], context)
                    row.update(department=result["department"], level=result["level"], persona=result["persona"],
                               persona_likelihood=result["likelihoods"][result["persona"]],
                               secondary_persona=result["secondary_persona"] or "",
                               economic_buyer_likelihood=result["likelihoods"]["economic_buyer"],
                               decision_maker_likelihood=result["likelihoods"]["decision_maker"],
                               title_confidence=result["title_confidence"])
                    writer.writerow(row)
            print(f"Wrote {len(rows)} contacts to {args.out}")
    except (ValueError, FileNotFoundError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
