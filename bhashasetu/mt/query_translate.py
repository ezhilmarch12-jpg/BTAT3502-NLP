"""BhashaSetu — Telugu → English query translation for cross-lingual search (Week 12, PI-5)."""
from bhashasetu.mt.ibm1 import PARALLEL, IBMModel1
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import detect_script, normalize_text, tokenize

FALLBACK = {"తేదీ": "date", "చివరి": "last", "బస్సు": "bus", "ఆఫీసు": "office", "కార్డు": "card", "రసీదు": "receipt",
            "దరఖాస్తు": "apply", "చెల్లించ": "pay", "సమాచారం": "information", "సర్టిఫికెట్": "certificate"}
STOP_EN = {"is", "the", "are", "a", "of", "for", "<NULL>", "how", "much", "what", "when", "where", "who", "can", "i"}

_PAIRS = [(normalize_text(f), e) for f, e in PARALLEL]     # same Unicode form as user input (no ZWNJ)
_MODEL = IBMModel1(_PAIRS, iterations=15)
_KNOWN = {w for f, _ in _PAIRS for w in f.split()}


def translate_word(w: str) -> str | None:
    """Best English content word for a Telugu word (exact, then stem, then fallback lexicon)."""
    w = normalize_text(w)
    for cand in (w, analyse_te(w)[0]):
        if cand in _KNOWN:
            top = _MODEL.best_english(cand, 3)
            content = [e for e in top if e not in STOP_EN and _MODEL.t[e][cand] >= 0.3]
            return content[0] if content else None     # question words (ఎంత → how much) carry no search content
        for te, en in FALLBACK.items():
            if normalize_text(te) == cand or cand.startswith(normalize_text(te)):
                return en
    return None


def translate_query(q: str) -> list[str]:
    """English search terms for a Telugu query; English queries pass through as tokens."""
    if detect_script(q) != "te":
        return [t for t in tokenize(q) if t.isalpha() and t not in STOP_EN]
    out = []
    for t in tokenize(q):
        w = translate_word(t) if t not in "?.!" else None
        if w and w not in out:
            out.append(w)
    return out
