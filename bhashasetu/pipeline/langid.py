"""BhashaSetu — naive Bayes language identification (Week 6, PI-2)."""
import math
from collections import Counter, defaultdict

from nltk.corpus import indian, treebank

_FILES = {"hi": "hindi", "mr": "marathi", "te": "telugu", "bn": "bangla"}


class LangID:
    """Character-bigram naive Bayes over en, hi, mr, te, bn, trained on NLTK corpora."""

    def __init__(self, n: int = 2):
        self.n = n
        texts, labels = [], []
        for s in treebank.sents()[:1200]:
            texts.append(" ".join(w for w in s if not w.startswith("*") and w not in ("0", "-NONE-"))); labels.append("en")
        for code, f in _FILES.items():
            for s in indian.sents(f"{f}.pos"):
                texts.append(" ".join(s)); labels.append(code)
        self.counts, self.totals = defaultdict(Counter), Counter()
        docs = Counter(labels)
        self.prior = {c: math.log(docs[c] / len(labels)) for c in docs}
        for t, c in zip(texts, labels):
            g = self._grams(t)
            self.counts[c].update(g)
            self.totals[c] += len(g)
        self.vocab = len(set().union(*[set(v) for v in self.counts.values()]))

    def _grams(self, text):
        t = f" {text.lower()} "
        return [t[i:i + self.n] for i in range(len(t) - self.n + 1)]

    def scores(self, text: str) -> dict:
        return {c: self.prior[c] + sum(math.log((self.counts[c][g] + 1) / (self.totals[c] + self.vocab)) for g in self._grams(text))
                for c in self.counts}

    def predict(self, text: str) -> str:
        s = self.scores(text)
        return max(s, key=s.get)
