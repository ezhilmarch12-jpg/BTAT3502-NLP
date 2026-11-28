"""BhashaSetu — Anusaraka-style layered Telugu→English gloss (Week 13, PI-5)."""
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import normalize_text

TE_EN = {normalize_text(k): v for k, v in {
    "రవి": "Ravi", "ప్రియ": "Priya", "విద్యార్థి": "student", "విద్యార్థులు": "students", "పుస్తకం": "book", "లైబ్రరీ": "library",
    "హాల్": "hall", "పరీక్ష": "exam", "ఫలితా": "result", "ఫలితాలు": "results", "ఫీజు": "fee", "హాస్టల్": "hostel", "ఆఫీసు": "office",
    "చెల్లించాలి": "pay.must", "ఉంది": "is.there", "ఎక్కడ": "where", "ఎప్పుడు": "when", "ఎంత": "how-much", "నాకు": "to-me",
    "కావాలి": "is-needed", "సమాచారం": "information", "గురించి": "about", "స్కాలర్‌షిప్": "scholarship", "తేదీ": "date",
    "చివరి": "last", "దరఖాస్తు": "application", "సెమిస్టర్": "semester", "బస్సు": "bus"}.items()}
SUFFIX_EN = {"PL": "-s", "PL.OBL": "-s", "LOC": "in", "LOC.GEN": "in-which", "DAT": "to/for", "ACC": "(obj)", "INS": "with",
             "ABL": "from", "ON": "on", "ADV": "-ly", "PL.DAT": "to/for -s", "PL.ACC": "-s (obj)", "PL.INS": "with -s", "PL.LOC": "in -s"}
_PREP = {"in", "to/for", "with", "from", "on", "in-which"}


def gloss(sentence: str) -> dict:
    """Return {'layers': [(word, morphs, gloss), ...], 'reading': str}; unknown words appear as [word?]."""
    layers, reading = [], []
    for w in sentence.rstrip("?.!").split():
        nw = normalize_text(w)
        stem, sufs = (nw, []) if nw in TE_EN else analyse_te(nw)
        g = TE_EN.get(stem, f"[{stem}?]")
        sg = [SUFFIX_EN[s] for s in sufs]
        layers.append((w, stem + ("+" + "+".join(sufs) if sufs else ""), " ".join([g] + sg)))
        pre = [x for x in sg if x in _PREP]
        reading.append(" ".join(pre + [g] + [x for x in sg if x not in _PREP]))
    return {"layers": layers, "reading": " ".join(reading)}
