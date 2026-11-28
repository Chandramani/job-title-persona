# job-title-persona

Reads a job title and predicts three things: the **department**, the **job level**, and the person's likely **role in a purchase** (economic buyer, decision maker, champion and so on).

Department and level come from an ontology you can replace, so the predictions follow your company's own taxonomy without code changes. The sales persona is built on top of them and depends on what you sell and to whom.

```
"Sr. VP, Mktg"  ->  normalise  ->  match against the ontology  ->  department: marketing, level: vp
                                                                          |
                              what you sell + company size  ->  persona rules  ->  economic buyer 0.65, decision maker 0.30
```

Standard library only. Python 3.10 or later.

## Run it

```
python -m title_persona classify "Sr. VP, Marketing"
```

```json
{
  "title": "Sr. VP, Marketing",
  "normalized": "senior vice president marketing",
  "department": "marketing",
  "department_confidence": 0.85,
  "department_evidence": ["marketing"],
  "level": "vp",
  "level_rank": 6,
  "level_confidence": 0.95,
  "level_evidence": ["senior vice president"]
}
```

(Some fields are left out here. The full output also has the canonical labels and the runner-up department.)

```
python -m title_persona persona "VP of Sales" --sells-to sales --also-touches revenue_operations marketing --employees 800
```

```json
{
  "title": "VP of Sales",
  "department": "sales",
  "level": "vp",
  "relation_to_sale": "target",
  "segment": "mid_market",
  "persona": "economic_buyer",
  "secondary_persona": "decision_maker",
  "likelihoods": {"economic_buyer": 0.65, "decision_maker": 0.3, "champion": 0.05, "...": 0.0},
  "rule": "Top of the buying department",
  "why": "A vice president or chief of the department the product serves owns that department's budget.",
  "title_confidence": 0.85,
  "is_economic_buyer": true,
  "is_decision_maker": false
}
```

Score a whole contact list:

```
python -m title_persona batch contacts.csv --sells-to sales --employees 800 --out scored.csv
```

## How a title is read

1. **Normalise.** Lowercase, strip punctuation, spell out abbreviations. "Sr. VP, Mktg" becomes "senior vice president marketing", and "CFO" becomes "chief financial officer".
2. **Match.** Find the ontology's keywords in the title, longest phrase first, with no two matches sharing a word. "Sales Engineer" matches the phrase "sales engineer", so "engineer" can't also pull it towards Engineering.
3. **Decide the department.** Add up the weights of each department's matches. The highest total wins.
4. **Decide the level.** The most senior match wins, so "Senior Director" is a director. Some phrases override that: "Product Manager" and "Account Manager" contain "manager" and manage no one, and "Assistant to the VP" is not a VP. "Senior" lifts an individual contributor one step and changes nothing else.
5. **Fall back.** If no keyword matched the department, a small classifier learned from your labelled titles is asked, if you trained one. Otherwise the answer is "unknown".

Every result lists the words that produced it.

## The built-in ontology

**16 departments:** Executive and General Management, Sales, Revenue Operations and Enablement, Marketing, Customer Success and Support, Engineering, Product, Design, Data and Analytics, Information Technology, Security, Finance, Human Resources, Legal, Procurement, Operations.

**7 levels,** with a rank used for comparisons:

| Rank | Level | Examples |
|---|---|---|
| 7 | C-Level and Founders | CEO, CFO, Founder, Owner, President |
| 6 | Vice President | VP, SVP, EVP, General Manager, Managing Director |
| 5 | Director | Director, Head of, Chief of Staff, General Counsel |
| 4 | Manager | Manager, Supervisor, Team Lead |
| 3 | Senior Individual Contributor | Senior, Staff, Principal, Lead, Architect |
| 2 | Individual Contributor | Engineer, Analyst, Account Executive, Product Manager |
| 1 | Entry Level | Intern, Junior, Associate, Assistant |

It lives in `title_persona/default_ontology.json`. Some placements are judgment calls: "Head of" is filed as Director, and sales enablement sits with Revenue Operations. Change them with your own file.

## Use your own ontology

Pass a JSON file with `--ontology`, or `Ontology.load(path)` in code. It works in one of two modes:

- **`"mode": "extend"`** (the default) starts from the built-in ontology and applies your changes.
- **`"mode": "replace"`** starts empty, so only what you list exists.

What you can do in the file:

| You want to | Write |
|---|---|
| Add a keyword to a department | `{"id": "sales", "keywords": ["deal closer"]}` |
| Make a keyword count for more | `{"term": "partnerships", "weight": 3.0}` |
| Add a department | `{"id": "partnerships", "name": "Partnerships", "keywords": [...]}` |
| Merge built-in departments into yours | `{"id": "revenue", "inherits": ["sales", "marketing"]}` |
| Drop a keyword or a department | `"remove_keywords": ["growth"]`, `"remove_departments": ["design"]` |
| Define your own levels | `{"id": "leadership", "inherits": ["c_level", "vp"]}` |
| Add an abbreviation | `"abbreviations": {"gtm": "go to market"}` |

A keyword you assign is taken away from wherever the built-in ontology had it, so your file always wins.

`examples/custom_ontology.json` lays a three-department, three-level company taxonomy over the built-in one in 20 lines:

```
python -m title_persona classify "VP of Sales" --ontology examples/custom_ontology.json
```

| Title | Built-in | With the custom ontology |
|---|---|---|
| VP of Sales | sales, vp | revenue, leadership |
| Sr. Software Engineer | engineering, senior_ic | technology, staff |
| CFO | finance, c_level | g_and_a, leadership |
| Procurement Specialist | procurement, ic | g_and_a, staff |

**The detail isn't lost.** Each keyword remembers the built-in label it came from. The result carries `canonical_department`, `canonical_level` and `level_rank` alongside your labels, which is why the persona predictor still tells a VP from a C-level officer when your ontology calls both "Leadership".

## Sales personas

A title alone doesn't make someone an economic buyer. A VP of Sales holds the budget for a sales tool and is a bystander for a payroll system. So the persona needs a selling context:

- **`--sells-to`**: the department the product is for.
- **`--also-touches`**: neighbouring departments it affects.
- **`--employees`**: the size of the customer, which decides how far down the budget sits.

| Persona | Meaning |
|---|---|
| `economic_buyer` | Holds the budget and gives final approval |
| `decision_maker` | Chooses which product to buy |
| `executive_sponsor` | A senior executive who backs or blesses the purchase |
| `champion` | Wants it and argues for it internally |
| `influencer` | Is consulted and can sway the choice |
| `technical_evaluator` | Tests whether it works and fits |
| `gatekeeper` | Can block or slow it: procurement, legal, security, finance |
| `end_user` | Will use it |
| `not_involved` | No connection to this purchase |

Selling a sales tool to an 800-person company:

| Title | Persona | Runner-up |
|---|---|---|
| VP of Sales | economic buyer (0.65) | decision maker |
| Director of Sales | decision maker (0.60) | economic buyer |
| Sales Manager | champion (0.55) | decision maker |
| Account Executive | end user (0.80) | champion |
| CEO | executive sponsor (0.45) | economic buyer |
| CFO | economic buyer (0.45) | gatekeeper |
| Sales Operations Manager | technical evaluator (0.55) | champion |
| Procurement Specialist | gatekeeper (0.70) | not involved |
| HR Generalist | not involved (0.85) | influencer |

Change the context and the answer changes. At a 40-person company the CEO becomes the economic buyer and a Sales Manager becomes the decision maker. Selling payroll software, the VP of Sales is not involved and the VP of People is the economic buyer.

**How it decides.** The department is placed relative to the sale (target, adjacent, control, technical, executive or other). The first rule in `title_persona/persona_rules.json` that fits the relation, level and company size gives a score for each persona. The rules are plain data with a one-line reason each. Pass your own with `--rules` to match how your buyers actually buy.

**The likelihoods are judgments, not measurements.** They add up to 1 and rank the personas, but they come from rules I wrote, not from closed deals. If you have won and lost deals with contact roles recorded, use them to check and adjust the rules.

## Accuracy

Two labelled sets are in `examples/`:

| Set | Titles | Department | Level | Note |
|---|---|---|---|---|
| `labelled_titles.csv` | 145 | 100% | 100% | The ontology was fixed against this set, so this is an upper bound |
| `heldout_titles.csv` | 45 | 89% | 96% | Written after the ontology was final and never tuned on |

The held-out misses, left as they are:

```
Titles: 45
Department accuracy: 89%
Level accuracy:      96%
  MISS 'Group Product Manager': level expected manager, got ic
  MISS 'Partner': department expected executive, got unknown; level expected c_level, got ic
  MISS 'Technical Program Manager': department expected engineering, got product
  MISS 'Scrum Master': department expected engineering, got unknown
  MISS 'Research Scientist': department expected data, got unknown
  MISS 'President and COO': department expected executive, got operations
```

Both sets were written by the same person who wrote the ontology, and are small. Expect lower accuracy on real contact data, which has typos, other languages, several roles in one field and titles from industries this ontology has few words for. Run `python -m title_persona evaluate your_titles.csv` on a labelled sample of your own before relying on it.

The learned fallback is weak by itself: trained on the 145 titles and tested by cross-validation, it gets about 42% of departments right across 16 classes. It only runs when no keyword matched, and its confidence is capped below that of any keyword match.

## Use it in code

```python
from title_persona.classifier import TitleClassifier
from title_persona.ontology import Ontology
from title_persona.persona import PersonaPredictor, SellingContext

classifier = TitleClassifier(Ontology.load("examples/custom_ontology.json"))
print(classifier.classify("Head of GTM"))

predictor = PersonaPredictor(classifier)
context = SellingContext(target_departments=["sales"], adjacent_departments=["marketing"], employees=800)
print(predictor.predict("Director of Sales", context)["persona"])   # decision_maker
```

`SellingContext` takes built-in department ids even when you use your own ontology.

## Limits

- **English titles only.**
- **Keyword based.** A title with no word the ontology knows comes back "unknown" ("Scrum Master", "Research Scientist" above). Add the keyword, or train the fallback.
- **One role per title.** "President and COO" gets one department.
- **Confidence is a rule of thumb** about how clear the match was. It is not a calibrated probability.
- **Persona likelihoods are hand-set.** See above.
- **A title is weak evidence of buying power.** Two directors of sales at different companies hold different budgets. Treat the persona as a starting guess for who to approach, and correct it as the deal shows you otherwise.
- **Company context is one number.** Industry, ownership and how the company buys are not considered.

## Tests

```
python -m unittest discover -s tests
```
