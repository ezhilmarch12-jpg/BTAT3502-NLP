"""BhashaSetu — question frames: wh-word, answer type, focus, gap role (Week 7, PI-3)."""
import nltk

from bhashasetu.pipeline.analyze import pos_tag
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import detect_script, tokenize

ANSWER_TYPE = {"who": "PERSON", "whom": "PERSON", "what": "THING", "when": "TIME", "where": "PLACE",
               "how much": "AMOUNT", "how many": "NUMBER", "how": "METHOD", "which": "CHOICE"}
TE_WH = {"ఎవరు": "who", "ఎవరిని": "whom", "ఏమిటి": "what", "ఏది": "which", "ఎక్కడ": "where",
         "ఎప్పుడు": "when", "ఎంత": "how much", "ఎన్ని": "how many", "ఎలా": "how"}
_AUX = {"MD", "VBD", "VBZ", "VBP"}
AUX_WORDS = {"did", "do", "does", "can", "could", "will", "would", "should", "is", "are", "was", "were"}
VERBS = {"meet", "submit", "pay", "apply", "download", "check", "get", "open", "announce", "find", "contact", "collect"}


def question_frame(q: str) -> dict:
    """Return {'lang', 'wh', 'type', 'focus', 'gap role'} for an English or Telugu question."""
    if detect_script(q) == "te":
        toks = [t for t in tokenize(q) if t not in "?.!"]
        hits = [(i, t) for i, t in enumerate(toks) if t in TE_WH]
        if not hits:
            return {"lang": "te", "wh": None, "type": "YES/NO" if q.strip().endswith("?") else "STATEMENT", "focus": None, "gap role": None}
        i, t = hits[0]
        nouns = [analyse_te(w)[0] for w, tag in pos_tag(q) if tag.startswith("NN") and w != t]
        return {"lang": "te", "wh": t, "type": ANSWER_TYPE[TE_WH[t]], "focus": nouns[-1] if nouns else None,
                "gap role": "in situ"}
    tags = pos_tag(q)
    words = [w for w, _ in tags if w not in "?.!"]
    two = " ".join(words[:2])
    wh = two if two in ANSWER_TYPE else (words[0] if words and words[0] in ANSWER_TYPE else None)
    if wh is None:
        return {"lang": "en", "wh": None, "type": "YES/NO" if tags and tags[0][1] in _AUX else "STATEMENT", "focus": None, "gap role": None}
    nouns = [w for w, t in tags if t.startswith("NN") and w not in VERBS]
    nxt = words[len(wh.split())] if len(words) > len(wh.split()) else ""
    role = "adjunct" if ANSWER_TYPE[wh] in ("TIME", "PLACE", "METHOD", "AMOUNT") else ("object" if nxt in AUX_WORDS else "subject")
    return {"lang": "en", "wh": wh, "type": ANSWER_TYPE[wh], "focus": nouns[-1] if nouns else None, "gap role": role}
