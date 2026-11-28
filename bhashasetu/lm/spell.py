"""BhashaSetu — LM-based query spelling correction and auto-complete (Week 11, PI-4)."""
import math

from nltk.corpus import treebank

from bhashasetu.lm.corpus import DOMAIN_QUERIES
from bhashasetu.lm.ngram import NgramLM

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def edits1(w):
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return ({a + b[1:] for a, b in splits if b} | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1} |
            {a + c + b[1:] for a, b in splits if b for c in LETTERS} | {a + c + b for a, b in splits for c in LETTERS})


class QuerySpeller:
    """Noisy channel: argmax_c log2 P_LM(c | previous word) - edit_cost * edits."""

    def __init__(self, lam=0.7, edit_cost=4.0):
        dom = [q.split() for q in DOMAIN_QUERIES]
        gen = [[w.lower() for w in s if w.isalpha()] for s in treebank.sents()]
        self.dom, self.gen = NgramLM(dom, 2, "kn", min_count=1), NgramLM(gen, 2, "kn", min_count=1)
        self.lam, self.edit_cost = lam, edit_cost
        self.words = {w for q in dom for w in q} | {w for w, c in self.gen.c[1].items() for w in [w[0]] if c >= 3}

    def p(self, w, prev):
        return self.lam * self.dom.prob(w, (prev,)) + (1 - self.lam) * self.gen.prob(w, (prev,))

    def candidates(self, w):
        if w in self.words:
            return [(w, 0)]
        e1 = {c for c in edits1(w) if c in self.words}
        if e1:
            return [(c, 1) for c in e1]
        e2 = {c for x in edits1(w) for c in edits1(x) if c in self.words}
        return [(c, 2) for c in e2] or [(w, 0)]

    def correct(self, query: str) -> str:
        out, prev = [], "<s>"
        for w in query.lower().split():
            best = max(self.candidates(w), key=lambda ce: math.log2(self.p(ce[0], prev)) - self.edit_cost * ce[1])[0]
            out.append(best); prev = best
        return " ".join(out)

    def complete(self, prefix: str, k: int = 3) -> list[str]:
        prev = prefix.lower().split()[-1] if prefix.strip() else "<s>"
        vocab = {w for q in DOMAIN_QUERIES for w in q.split()}
        return sorted(vocab, key=lambda w: -self.p(w, prev))[:k]
