"""BhashaSetu — CYK parser for query grammars (Week 4, PI-2)."""
import nltk
from nltk import CFG, Tree

QUERY_GRAMMAR = '''
  S    -> Wh Aux NP | Wh Aux NP VP | Aux NP VP | NP VP | VP
  NP   -> Det N | Det Adj N | Det N N | N | Pro | NP PP
  VP   -> V | V NP | V PP | V NP PP
  PP   -> P NP
  Det  -> 'the' | 'a' | 'my'
  Adj  -> 'final' | 'new' | 'semester' | 'hostel'
  N    -> 'exam' | 'results' | 'fee' | 'form' | 'library' | 'scholarship' | 'office' | 'hall' | 'semester' | 'hostel' | 'ticket'
  Pro  -> 'i'
  V    -> 'submit' | 'apply' | 'pay' | 'download' | 'check' | 'announced' | 'open'
  Aux  -> 'is' | 'are' | 'can' | 'do' | 'will'
  Wh   -> 'when' | 'where' | 'how'
  P    -> 'for' | 'to' | 'in' | 'of'
'''


class CYKParser:
    """CYK parser over a CFG converted to Chomsky normal form."""

    def __init__(self, grammar_text: str = QUERY_GRAMMAR):
        self.cnf = CFG.fromstring(grammar_text).chomsky_normal_form()
        self.lex = {}
        self.unary, self.binary = [], []
        for p in self.cnf.productions():
            rhs = p.rhs()
            if len(rhs) == 1 and isinstance(rhs[0], str):
                self.lex.setdefault(rhs[0], []).append(str(p.lhs()))
            elif len(rhs) == 1:
                self.unary.append((str(p.lhs()), str(rhs[0])))
            else:
                self.binary.append((str(p.lhs()), str(rhs[0]), str(rhs[1])))

    def parse(self, sentence: str):
        """Return an nltk.Tree for the sentence, or None if the grammar cannot parse it."""
        words = [w.strip("?.,!").lower() for w in sentence.split()]
        n, back = len(words), {}
        chart = [[set() for _ in range(n + 1)] for _ in range(n + 1)]
        for i, w in enumerate(words):
            for A in self.lex.get(w, []):
                chart[i][i + 1].add(A); back[(i, i + 1, A)] = w
            for A, B in self.unary:
                if B in chart[i][i + 1]:
                    chart[i][i + 1].add(A); back[(i, i + 1, A)] = (B,)
        for span in range(2, n + 1):
            for i in range(n - span + 1):
                j = i + span
                for k in range(i + 1, j):
                    for A, B, C in self.binary:
                        if B in chart[i][k] and C in chart[k][j] and (i, j, A) not in back:
                            chart[i][j].add(A); back[(i, j, A)] = (k, B, C)
        if "S" not in chart[0][n]:
            return None
        return self._build(back, 0, n, "S")

    def _build(self, back, i, j, A):
        bp = back[(i, j, A)]
        if isinstance(bp, str):
            kids = [bp]
        elif len(bp) == 1:
            kids = [self._build(back, i, j, bp[0])]
        else:
            k, B, C = bp
            kids = [self._build(back, i, k, B), self._build(back, k, j, C)]
        flat = []
        for kid in kids:
            flat.extend(list(kid) if isinstance(kid, Tree) and "@" in kid.label() else [kid])
        return Tree(A, flat)
