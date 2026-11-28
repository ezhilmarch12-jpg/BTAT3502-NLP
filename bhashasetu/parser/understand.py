"""BhashaSetu — PI-3 question understanding: frame + gap + preferred parse (Week 9)."""
from nltk import CFG, ChartParser, Tree

from bhashasetu.parser.gaps import locate_gap
from bhashasetu.parser.questions import question_frame

PREF_GRAMMAR = CFG.fromstring('''
  S    -> Wh Aux NP VP | Wh Aux NP | Aux NP VP | NP VP
  Wh   -> 'what' | 'who'
  NP   -> Det N | Det N N | Det N PP | Pro | N
  VP   -> V | V NP | V NP PP | V PP
  PP   -> P NP
  Det  -> 'the' | 'a' | 'my'
  N    -> 'form' | 'office' | 'fee' | 'hostel' | 'exam' | 'results' | 'library' | 'scholarship' | 'portal' | 'semester' | 'counter' | 'student'
  Pro  -> 'i'
  V    -> 'submit' | 'pay' | 'apply' | 'check' | 'download' | 'open'
  Aux  -> 'can' | 'do' | 'did' | 'is' | 'are' | 'will'
  Wh   -> 'where' | 'how' | 'when'
  P    -> 'to' | 'at' | 'for' | 'on' | 'in' | 'of'
''')
_PARSER = ChartParser(PREF_GRAMMAR)


def _nodes(t: Tree) -> int:
    return sum(1 for _ in t.subtrees())


def preferred_parse(sentence: str):
    """All parses ranked by minimal attachment (fewest nodes); returns (best tree or None, number of parses)."""
    words = [w.strip("?.!,").lower() for w in sentence.split()]
    try:
        trees = list(_PARSER.parse(words))
    except ValueError:
        return None, 0
    return (min(trees, key=_nodes) if trees else None), len(trees)


def understand(question: str) -> dict:
    """One call for BhashaSetu: language, wh-word, answer type, focus, gap and the preferred parse."""
    frame = question_frame(question)
    gap = locate_gap(question) if frame["lang"] == "en" else None
    tree, n = preferred_parse(question) if frame["lang"] == "en" else (None, 0)
    return {**frame, "gap": gap, "parses": n, "tree": tree._pformat_flat("", "()", False) if tree else None}
