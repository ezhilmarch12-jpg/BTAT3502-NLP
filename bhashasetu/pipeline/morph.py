"""BhashaSetu — rule-based Telugu morphological analysis (Week 5, PI-2)."""
import re

from bhashasetu.pipeline.normalize import normalize_text, tokenize

MEANING = {"లు": "PL", "ల": "PL.OBL", "లో": "LOC", "లోని": "LOC.GEN", "కు": "DAT", "కి": "DAT", "ని": "ACC", "ను": "ACC",
           "తో": "INS", "నుండి": "ABL", "నుంచి": "ABL", "పై": "ON", "గా": "ADV", "లకు": "PL.DAT", "లను": "PL.ACC",
           "లతో": "PL.INS", "లలో": "PL.LOC"}
SUFFIXES = sorted(MEANING, key=len, reverse=True)


def analyse_te(word: str, min_stem: int = 3) -> tuple[str, list[str]]:
    """Strip suffixes right-to-left, longest first; return (stem, glosses)."""
    stem, glosses = normalize_text(word), []
    changed = True
    while changed:
        changed = False
        for sfx in SUFFIXES:
            if stem.endswith(sfx) and len(stem) - len(sfx) >= min_stem:
                stem, glosses = stem[: -len(sfx)], [MEANING[sfx]] + glosses
                changed = True
                break
    return stem, glosses


def stem_tokens(text: str) -> list[str]:
    """Tokenize and reduce Telugu words to stems (English tokens pass through unchanged)."""
    out = []
    for tok in tokenize(text):
        out.append(analyse_te(tok)[0] if re.search("[\u0C05-\u0C39]", tok) else tok)
    return out
