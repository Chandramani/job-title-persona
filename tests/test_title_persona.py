import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from title_persona.__main__ import main
from title_persona.classifier import TitleClassifier, find_matches
from title_persona.evals import cross_validate_fallback, evaluate, load_labelled
from title_persona.learned import NaiveBayes
from title_persona.ontology import Ontology, Term, tokenize
from title_persona.persona import PERSONAS, PersonaPredictor, SellingContext

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = Ontology.default()


def read(title, classifier=None):
    result = (classifier or TitleClassifier()).classify(title)
    return result["department"], result["level"]


class NormalisationTests(unittest.TestCase):
    def test_abbreviations_and_punctuation(self):
        abbreviations = DEFAULT.abbreviations
        self.assertEqual(tokenize("Sr. VP, Mktg", abbreviations), ["senior", "vice", "president", "marketing"])
        self.assertEqual(tokenize("Co-Founder & CEO", abbreviations),
                         ["co", "founder", "and", "chief", "executive", "officer"])
        self.assertEqual(tokenize("FP&A Analyst", abbreviations),
                         ["financial", "planning", "and", "analysis", "analyst"])
        self.assertEqual(tokenize("Director - IT (EMEA)", abbreviations),
                         ["director", "information", "technology", "emea"])
        self.assertEqual(tokenize("", abbreviations), [])

    def test_longest_phrase_wins_and_matches_do_not_overlap(self):
        terms = [Term(("sales",), "sales", "sales"), Term(("engineer",), "eng", "eng"),
                 Term(("sales", "engineer"), "sales", "sales")]
        matches = find_matches(["senior", "sales", "engineer"], terms)
        self.assertEqual([(position, term.phrase) for position, term in matches], [(1, ("sales", "engineer"))])


class DepartmentTests(unittest.TestCase):
    def test_plain_titles(self):
        for title, department in [("VP of Sales", "sales"), ("CFO", "finance"), ("Software Engineer", "engineering"),
                                  ("Head of Marketing", "marketing"), ("HR Generalist", "hr"), ("CISO", "security"),
                                  ("Director, Revenue Operations", "revenue_operations"), ("Paralegal", "legal")]:
            self.assertEqual(read(title)[0], department, title)

    def test_compound_titles_go_to_the_role_not_the_modifier(self):
        self.assertEqual(read("Sales Engineer")[0], "sales")
        self.assertEqual(read("Engineering Recruiter")[0], "hr")
        self.assertEqual(read("Marketing Operations Specialist")[0], "revenue_operations")
        self.assertEqual(read("Product Designer")[0], "design")
        self.assertEqual(read("Sales Operations Manager")[0], "revenue_operations")

    def test_vice_president_is_not_read_as_president(self):
        self.assertEqual(read("Vice President of Sales"), ("sales", "vp"))
        self.assertEqual(read("President"), ("executive", "c_level"))

    def test_unknown_title_says_so(self):
        result = TitleClassifier().classify("Barista")
        self.assertEqual((result["department"], result["department_confidence"]), ("unknown", 0.0))
        self.assertEqual((result["level"], result["level_source"]), ("ic", "default"))
        self.assertEqual(TitleClassifier().classify("")["department"], "unknown")

    def test_result_shows_its_evidence_and_confidence(self):
        result = TitleClassifier().classify("Sr. VP, Marketing")
        self.assertEqual(result["normalized"], "senior vice president marketing")
        self.assertEqual(result["department_evidence"], ["marketing"])
        self.assertEqual(result["level_evidence"], ["senior vice president"])
        clear = TitleClassifier().classify("Data Scientist")["department_confidence"]
        contested = TitleClassifier().classify("CTO & Co-Founder")
        self.assertGreater(clear, contested["department_confidence"])
        self.assertEqual(contested["department_alternative"], "executive")


class LevelTests(unittest.TestCase):
    def test_ladder(self):
        for title, level in [("CEO", "c_level"), ("Founder", "c_level"), ("SVP Sales", "vp"), ("Managing Director", "vp"),
                             ("Director of Engineering", "director"), ("Head of Sales", "director"),
                             ("Engineering Manager", "manager"), ("Team Lead, Support", "manager"),
                             ("Senior Accountant", "senior_ic"), ("Staff Engineer", "senior_ic"),
                             ("Accountant", "ic"), ("Marketing Intern", "entry"), ("Junior Developer", "entry")]:
            self.assertEqual(read(title)[1], level, title)

    def test_titles_with_manager_in_them_that_do_not_manage_people(self):
        for title in ["Product Manager", "Account Manager", "Customer Success Manager", "Project Manager",
                      "Technical Account Manager"]:
            self.assertEqual(read(title)[1], "ic", title)
        self.assertEqual(read("Senior Product Manager")[1], "senior_ic")
        self.assertEqual(read("Director of Product Management")[1], "director")

    def test_most_senior_word_wins_unless_an_override_matches(self):
        self.assertEqual(read("Senior Director of Sales")[1], "director")
        self.assertEqual(read("Associate Director")[1], "director")
        self.assertEqual(read("Assistant Manager")[1], "manager")
        self.assertEqual(read("Assistant to the VP of Sales"), ("sales", "ic"))
        self.assertEqual(read("Executive Assistant to the CEO")[1], "ic")
        self.assertEqual(read("Chief of Staff")[1], "director")
        self.assertEqual(read("Account Executive")[1], "ic")
        self.assertEqual(read("Product Owner")[1], "ic")

    def test_senior_lifts_only_individual_contributors(self):
        self.assertEqual(read("Senior Manager")[1], "manager")
        self.assertEqual(read("Senior Intern")[1], "entry")
        self.assertEqual(read("Lead")[1], "senior_ic")


class OntologyTests(unittest.TestCase):
    def test_default_is_complete(self):
        self.assertEqual(len(DEFAULT.departments), 16)
        self.assertEqual([info["rank"] for info in DEFAULT.levels.values()], [7, 6, 5, 4, 3, 2, 1])

    def test_extending_adds_a_keyword_without_touching_the_rest(self):
        ontology = Ontology.from_dict({"departments": [{"id": "sales", "keywords": ["deal closer"]}]})
        classifier = TitleClassifier(ontology)
        self.assertEqual(read("Deal Closer", classifier)[0], "sales")
        self.assertEqual(read("Deal Closer")[0], "unknown")
        self.assertEqual(read("CFO", classifier), ("finance", "c_level"))
        self.assertEqual(len(ontology.departments), 16)

    def test_a_new_department_and_a_weight_can_change_a_prediction(self):
        ontology = Ontology.from_dict({"departments": [
            {"id": "partnerships", "name": "Partnerships", "keywords": [{"term": "partnerships", "weight": 3.0},
                                                                         {"term": "alliances", "weight": 3.0}]}]})
        self.assertEqual(read("Director of Sales Partnerships")[0], "sales")
        self.assertEqual(read("Director of Sales Partnerships", TitleClassifier(ontology))[0], "partnerships")

    def test_removing_keywords_and_departments(self):
        ontology = Ontology.from_dict({"departments": [{"id": "marketing", "remove_keywords": ["growth"]}],
                                       "remove_departments": ["design"]})
        classifier = TitleClassifier(ontology)
        self.assertEqual(read("Head of Growth")[0], "marketing")
        self.assertEqual(read("Head of Growth", classifier)[0], "unknown")
        self.assertEqual(read("Graphic Designer", classifier)[0], "unknown")
        self.assertNotIn("design", ontology.departments)

    def test_custom_taxonomy_absorbs_built_in_labels_and_keeps_their_origin(self):
        ontology = Ontology.load(ROOT / "examples" / "custom_ontology.json")
        self.assertEqual(list(ontology.departments), ["executive", "revenue", "technology", "g_and_a"])
        self.assertEqual(set(ontology.levels), {"leadership", "management", "staff"})
        result = TitleClassifier(ontology).classify("VP of Sales")
        self.assertEqual((result["department"], result["canonical_department"]), ("revenue", "sales"))
        self.assertEqual((result["level"], result["canonical_level"], result["level_rank"]), ("leadership", "vp", 6))
        self.assertEqual(read("Sr. Software Engineer", TitleClassifier(ontology)), ("technology", "staff"))
        self.assertEqual(read("Procurement Specialist", TitleClassifier(ontology)), ("g_and_a", "staff"))
        self.assertEqual(read("Barista", TitleClassifier(ontology))[1], "staff")  # the custom default level
        self.assertEqual(read("Head of GTM", TitleClassifier(ontology))[0], "revenue")  # custom abbreviation and keyword

    def test_replace_mode_keeps_only_what_is_listed(self):
        ontology = Ontology.from_dict({"mode": "replace",
                                       "departments": [{"id": "gtm", "inherits": ["sales", "marketing"]},
                                                       {"id": "clinical", "keywords": ["nurse", "physician"]}],
                                       "levels": [{"id": "senior", "inherits": ["c_level", "vp", "director"]},
                                                  {"id": "other", "rank": 1, "keywords": ["nurse"]}],
                                       "default_level": "other"})
        classifier = TitleClassifier(ontology)
        self.assertEqual(set(ontology.departments), {"gtm", "clinical"})
        self.assertEqual(read("VP Marketing", classifier), ("gtm", "senior"))
        self.assertEqual(read("Nurse Practitioner", classifier), ("clinical", "other"))
        self.assertEqual(read("Software Engineer", classifier), ("unknown", "other"))

    def test_a_keyword_can_carry_its_own_rank(self):
        ontology = Ontology.from_dict({"levels": [{"id": "director", "keywords": [{"term": "squad lead", "rank": 4}]}]})
        result = TitleClassifier(ontology).classify("Squad Lead")
        self.assertEqual((result["level"], result["level_rank"]), ("director", 4))

    def test_bad_ontologies_are_rejected(self):
        with self.assertRaises(ValueError):
            Ontology.from_dict({"mode": "merge"})
        with self.assertRaises(ValueError):
            Ontology.from_dict({"departments": [{"id": "x", "inherits": ["no_such_department"]}]})
        with self.assertRaises(ValueError):
            Ontology.from_dict({"levels": [{"id": "new_level", "keywords": ["wizard"]}]})  # no rank
        with self.assertRaises(ValueError):
            Ontology.from_dict({"mode": "replace", "departments": [{"id": "a", "keywords": ["a"]}]})  # no levels


class FallbackTests(unittest.TestCase):
    def test_learned_fallback_places_titles_the_ontology_has_no_word_for(self):
        classifier = TitleClassifier()
        self.assertEqual(read("Billing Clerk", classifier)[0], "finance")       # "billing" is a keyword
        self.assertEqual(read("Collections Clerk", classifier)[0], "unknown")
        classifier.fit_fallback(["Collections Agent", "Collections Specialist", "Credit Collections Lead",
                                 "Yoga Instructor", "Fitness Instructor"],
                                ["finance", "finance", "finance", "hr", "hr"])
        result = classifier.classify("Collections Clerk")
        self.assertEqual((result["department"], result["department_source"]), ("finance", "learned"))
        self.assertLess(result["department_confidence"], 0.61)   # a learned guess never outranks a keyword match
        self.assertEqual(read("Zookeeper", classifier)[0], "unknown")  # nothing in common with training titles

    def test_fallback_labels_must_exist_in_the_ontology(self):
        with self.assertRaises(ValueError):
            TitleClassifier().fit_fallback(["Wizard"], ["magic"])

    def test_naive_bayes(self):
        model = NaiveBayes().fit(["sales rep", "sales lead", "java developer", "python developer"],
                                 ["sales", "sales", "eng", "eng"])
        label, probability = model.predict("senior developer")
        self.assertEqual(label, "eng")
        self.assertGreater(probability, 0.5)
        self.assertEqual(model.predict("xyz")[1], 0.0)
        with self.assertRaises(ValueError):
            NaiveBayes().fit([], [])


SELLING = SellingContext(["sales"], ["revenue_operations", "marketing", "customer_success"], employees=800)


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.predictor = PersonaPredictor()

    def persona(self, title, context=SELLING):
        return self.predictor.predict(title, context)["persona"]

    def test_roles_in_the_buying_department_by_level(self):
        self.assertEqual(self.persona("VP of Sales"), "economic_buyer")
        self.assertEqual(self.persona("Chief Revenue Officer"), "economic_buyer")
        self.assertEqual(self.persona("Director of Sales"), "decision_maker")
        self.assertEqual(self.persona("Sales Manager"), "champion")
        self.assertEqual(self.persona("Account Executive"), "end_user")

    def test_same_title_is_a_different_persona_for_a_different_product(self):
        selling_payroll = SellingContext(["hr", "finance"], employees=800)
        self.assertEqual(self.persona("VP of Sales"), "economic_buyer")
        self.assertEqual(self.persona("VP of Sales", selling_payroll), "not_involved")
        self.assertEqual(self.persona("VP of People", selling_payroll), "economic_buyer")

    def test_company_size_moves_the_budget_holder(self):
        small = SellingContext(["sales"], employees=40)
        self.assertEqual(self.persona("CEO", small), "economic_buyer")
        self.assertEqual(self.persona("CEO"), "executive_sponsor")
        self.assertEqual(self.persona("Sales Manager", small), "decision_maker")
        self.assertEqual(self.predictor.predict("CEO", SellingContext(["sales"]))["segment"], "mid_market")
        self.assertEqual(self.predictor.segment(50000), "enterprise")

    def test_control_and_technical_functions(self):
        self.assertEqual(self.persona("Procurement Specialist"), "gatekeeper")
        self.assertEqual(self.persona("General Counsel"), "gatekeeper")
        self.assertEqual(self.persona("IT Security Analyst"), "technical_evaluator")
        self.assertEqual(self.persona("Sales Operations Manager"), "technical_evaluator")
        self.assertEqual(self.persona("CFO"), "economic_buyer")
        self.assertEqual(self.persona("HR Generalist"), "not_involved")
        self.assertEqual(self.persona("Barista"), "not_involved")

    def test_output_has_likelihoods_flags_and_a_reason(self):
        result = self.predictor.predict("VP of Sales", SELLING)
        self.assertEqual(list(result["likelihoods"]), PERSONAS)
        self.assertAlmostEqual(sum(result["likelihoods"].values()), 1.0, places=2)
        self.assertTrue(result["is_economic_buyer"])
        self.assertFalse(result["is_decision_maker"])
        self.assertEqual(result["secondary_persona"], "decision_maker")
        self.assertIn("budget", result["why"])
        self.assertTrue(self.predictor.predict("Director of Sales", SELLING)["is_decision_maker"])
        self.assertEqual(self.predictor.predict("Barista", SELLING)["title_confidence"], 0.0)

    def test_persona_survives_a_custom_ontology(self):
        custom = PersonaPredictor(TitleClassifier(Ontology.load(ROOT / "examples" / "custom_ontology.json")))
        result = custom.predict("VP of Sales", SELLING)
        self.assertEqual((result["department"], result["level"], result["persona"]),
                         ("revenue", "leadership", "economic_buyer"))
        self.assertEqual(custom.predict("VP of Engineering", SELLING)["persona"], "technical_evaluator")
        self.assertEqual(custom.predict("Director of Sales", SELLING)["persona"], "decision_maker")
        self.assertEqual(custom.predict("Head of GTM", SELLING)["relation_to_sale"], "target")

    def test_rules_can_be_replaced(self):
        rules = json.loads((ROOT / "title_persona" / "persona_rules.json").read_text())
        rules["rules"].insert(0, {"name": "Directors sign here", "when": {"relation": "target", "min_rank": 5, "max_rank": 5},
                                  "scores": {"economic_buyer": 1.0}, "why": "Our deals are small."})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            path.write_text(json.dumps(rules))
            self.assertEqual(PersonaPredictor(rules_path=path).predict("Director of Sales", SELLING)["persona"],
                             "economic_buyer")
            rules["rules"][0]["scores"] = {"wizard": 1.0}
            path.write_text(json.dumps(rules))
            with self.assertRaises(ValueError):
                PersonaPredictor(rules_path=path)

    def test_every_combination_is_covered_by_some_rule(self):
        for department in list(DEFAULT.departments) + ["unknown"]:
            for rank in range(1, 8):
                for employees in (20, 500, 20000):
                    role = {"canonical_department": department}
                    context = SellingContext(["sales"], ["marketing"], employees)
                    _, relation = self.predictor._place(role, context)
                    segment = self.predictor.segment(employees)
                    self.assertTrue(any(self.predictor._fits(rule["when"], relation, department, rank, segment)
                                        for rule in self.predictor.rules["rules"]), (department, rank, employees))


class EvaluationTests(unittest.TestCase):
    def test_accuracy_on_both_labelled_sets(self):
        tuned = evaluate(TitleClassifier(), load_labelled(ROOT / "examples" / "labelled_titles.csv"))
        self.assertGreaterEqual(tuned["department_accuracy"], 0.97)
        self.assertGreaterEqual(tuned["level_accuracy"], 0.97)
        held_out = evaluate(TitleClassifier(), load_labelled(ROOT / "examples" / "heldout_titles.csv"))
        self.assertGreaterEqual(held_out["department_accuracy"], 0.80)
        self.assertGreaterEqual(held_out["level_accuracy"], 0.90)
        self.assertEqual(len(held_out["misses"]), 6)

    def test_labels_in_the_sets_exist_in_the_ontology(self):
        for name in ("labelled_titles.csv", "heldout_titles.csv"):
            rows = load_labelled(ROOT / "examples" / name)
            self.assertTrue({row["department"] for row in rows} <= set(DEFAULT.departments) | {"unknown"})
            self.assertTrue({row["level"] for row in rows} <= set(DEFAULT.levels))

    def test_fallback_alone_is_well_above_chance(self):
        rows = load_labelled(ROOT / "examples" / "labelled_titles.csv")
        self.assertGreater(cross_validate_fallback(rows, DEFAULT.abbreviations), 3 / 16)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([str(a) for a in argv])
        return status, out.getvalue(), err.getvalue()

    def test_classify_with_and_without_an_external_ontology(self):
        _, out, _ = self.run_cli("classify", "Sr. VP, Marketing")
        self.assertEqual((json.loads(out)["department"], json.loads(out)["level"]), ("marketing", "vp"))
        _, out, _ = self.run_cli("classify", "Sr. VP, Marketing", "--ontology", ROOT / "examples" / "custom_ontology.json")
        self.assertEqual((json.loads(out)["department"], json.loads(out)["level"]), ("revenue", "leadership"))

    def test_persona_and_batch(self):
        _, out, _ = self.run_cli("persona", "VP of Sales", "--sells-to", "sales", "--employees", 800)
        self.assertEqual(json.loads(out)["persona"], "economic_buyer")
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "contacts.csv", Path(tmp) / "scored.csv"
            source.write_text("name,title\nA,VP of Sales\nB,Account Executive\nC,Barista\n")
            status, out, _ = self.run_cli("batch", source, "--sells-to", "sales", "--out", target)
            self.assertEqual(status, 0)
            with target.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["persona"] for row in rows], ["economic_buyer", "end_user", "not_involved"])
            self.assertEqual(rows[0]["name"], "A")
            self.assertEqual(float(rows[0]["economic_buyer_likelihood"]), 0.65)
            status, _, err = self.run_cli("batch", source, "--sells-to", "sales", "--out", target,
                                          "--title-column", "job")
            self.assertEqual(status, 2)
            self.assertIn("No column named 'job'", err)

    def test_evaluate_ontology_listing_and_errors(self):
        _, out, _ = self.run_cli("evaluate", ROOT / "examples" / "heldout_titles.csv")
        self.assertIn("Department accuracy:", out)
        self.assertIn("MISS", out)
        _, out, _ = self.run_cli("ontology", "--ontology", ROOT / "examples" / "custom_ontology.json")
        self.assertIn("revenue: Revenue", out)
        self.assertEqual(self.run_cli("classify", "CEO", "--ontology", "missing.json")[0], 2)


if __name__ == "__main__":
    unittest.main()
