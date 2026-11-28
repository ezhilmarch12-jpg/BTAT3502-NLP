"""BhashaSetu — PI-1 levels-of-analysis report (Week 3)."""
import re

import nltk
import pandas as pd

from bhashasetu.pipeline.analyze import ner, pos_tag
from bhashasetu.pipeline.normalize import detect_script, tokenize

_CHUNKER = nltk.RegexpParser(r'''
  NP: {<DT|PRP\$>?<JJ>*<NN.*>+}
  PP: {<IN><NP>}
  VP: {<VB.*|MD><NP|PP>*}
''')


def speech_act(text: str) -> str:
    """Pragmatic level: question, indirect request, command or statement."""
    t = text.strip().lower()
    if re.match(r"^(can|could|would|will) you\b", t):
        return "request (indirect)"
    if t.endswith("?") or re.match(r"^(when|where|how|what|who|which|why|is|are|can|do|does)\b", t):
        return "question"
    if re.match(r"^(please )?(submit|send|check|apply|pay|show)\b", t):
        return "command"
    return "statement"


def chunks(text: str) -> str:
    """Syntactic level (English only): the phrase chunks as a flat bracketed string."""
    if detect_script(text) == "te":
        return "—"
    tree = _CHUNKER.parse(pos_tag(text))
    return " ".join(f"[{st.label()} {' '.join(w for w, _ in st.leaves())}]" for st in tree if hasattr(st, "label"))


def levels_report(queries: list[str]) -> pd.DataFrame:
    """One row per query: language, tokens, POS tags, chunks, entities and speech act."""
    rows = []
    for q in queries:
        tags = pos_tag(q)
        rows.append({"query": q, "lang": detect_script(q), "tokens": len(tokenize(q)),
                     "POS": " ".join(t for _, t in tags), "chunks": chunks(q),
                     "entities": "; ".join(f"{e}/{t}" for e, t in ner(q)) or "—",
                     "speech act": speech_act(q)})
    return pd.DataFrame(rows)
