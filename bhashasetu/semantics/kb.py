"""BhashaSetu — knowledge base answers via logical-form queries (Week 10, PI-4).

The FACTS are SAMPLE DATA for teaching; replace them with real university information.
"""
from bhashasetu.parser.understand import understand
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import normalize_text, tokenize

FACTS = {  # concept -> {answer type -> value}   (sample data)
    "exam": {"TIME": "SAMPLE: 8 December 2026, 10:00", "PLACE": "SAMPLE: Block A examination hall"},
    "results": {"TIME": "SAMPLE: 5 January 2027", "PLACE": "SAMPLE: university results portal"},
    "fee": {"AMOUNT": "SAMPLE: tuition ₹1,20,000 per year", "PLACE": "SAMPLE: accounts office, ground floor", "TIME": "SAMPLE: due 15 December 2026"},
    "hostel": {"AMOUNT": "SAMPLE: ₹45,000 per year", "PLACE": "SAMPLE: hostel office, Block C"},
    "library": {"PLACE": "SAMPLE: central library, Block B", "TIME": "SAMPLE: open 8:00–20:00"},
    "scholarship": {"METHOD": "SAMPLE: apply on the scholarship portal with the income certificate", "TIME": "SAMPLE: last date 20 December 2026"},
}
TE_CONCEPT = {normalize_text(k): v for k, v in {"పరీక్ష": "exam", "ఫలితాలు": "results", "ఫలితా": "results", "ఫీజు": "fee", "హాస్టల్": "hostel",
                                                 "లైబ్రరీ": "library", "స్కాలర్‌షిప్": "scholarship", "స్కాలర్షిప్": "scholarship"}.items()}
EN_CONCEPT = {"exam": "exam", "exams": "exam", "examination": "exam", "results": "results", "result": "results",
              "fee": "fee", "fees": "fee", "hostel": "hostel", "library": "library", "scholarship": "scholarship"}
PRED = {"TIME": "time", "PLACE": "place", "AMOUNT": "amount", "METHOD": "method", "PERSON": "contact", "THING": "item"}


def concepts(question: str) -> list[str]:
    """Concepts mentioned in the question (English words or Telugu stems), most specific last."""
    found = []
    for tok in tokenize(question):
        c = EN_CONCEPT.get(tok) or TE_CONCEPT.get(normalize_text(tok)) or TE_CONCEPT.get(analyse_te(tok)[0])
        if c and c not in found:
            found.append(c)
    return found


def logical_form(question: str) -> str:
    """The question as a lambda query, e.g. 'when is the exam' -> \\x.time(exam, x)."""
    f = understand(question)
    cs = concepts(question)
    if not cs or f["type"] not in PRED:
        return None
    concept = "hostel" if {"hostel", "fee"} <= set(cs) else cs[-1]
    return f"\\x.{PRED[f['type']]}({concept}, x)"


def answer(question: str) -> dict:
    """Evaluate the question's logical form against FACTS."""
    f = understand(question)
    lf = logical_form(question)
    if lf is None:
        return {"question": question, "lf": None, "answer": "I could not understand what this question asks for."}
    concept = lf.split("(")[1].split(",")[0]
    value = FACTS.get(concept, {}).get(f["type"])
    return {"question": question, "lf": lf, "answer": value or f"No {f['type'].lower()} is recorded for '{concept}'."}
