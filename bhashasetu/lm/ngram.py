"""BhashaSetu — n-gram language models: MLE, add-k and interpolated Kneser-Ney (Week 11)."""
import math
from collections import Counter, defaultdict

UNK, BOS, EOS = "<unk>", "<s>", "</s>"


class NgramLM:
    """Word n-gram LM (n = 1, 2 or 3). method: 'mle', 'addk' or 'kn'. Rare training words become <unk>."""

    def __init__(self, sents, n=2, method="kn", k=1.0, d=0.75, min_count=2):
        self.n, self.method, self.k, self.d = n, method, k, d
        counts = Counter(w for s in sents for w in s)
        self.vocab = {w for w, c in counts.items() if c >= min_count} | {UNK, EOS}
        self.c = [Counter() for _ in range(n + 1)]                     # c[m][ngram tuple]
        self.follow = [defaultdict(set) for _ in range(n + 1)]         # distinct continuations of a history
        self.precede = defaultdict(set)                                 # distinct left contexts of a word
        for s in sents:
            toks = [BOS] * (n - 1) + [self.map(w) for w in s] + [EOS]
            for m in range(1, n + 1):
                for i in range(len(toks) - m + 1):
                    g = tuple(toks[i:i + m])
                    if m > 1 or g[0] != BOS:
                        self.c[m][g] += 1
                    if m > 1:
                        self.follow[m][g[:-1]].add(g[-1])
                    if m == 2:
                        self.precede[g[1]].add(g[0])
        self.total = sum(self.c[1].values())
        self.n_bigram_types = sum(len(v) for v in self.precede.values())

    def map(self, w):
        return w if w in self.vocab else UNK

    def prob(self, w, hist=()):
        w = self.map(w)
        hist = tuple(self.map(h) if h != BOS else h for h in hist)[-(self.n - 1):] if self.n > 1 else ()
        return self._p(w, hist)

    def _p(self, w, hist):
        V = len(self.vocab)
        if not hist:                                                    # unigram level
            if self.method == "kn" and self.n > 1:                      # continuation probability
                return max(len(self.precede[w]), 0.5) / self.n_bigram_types
            if self.method == "addk":
                return (self.c[1][(w,)] + self.k) / (self.total + self.k * V)
            return self.c[1][(w,)] / self.total
        m = len(hist) + 1
        ch, chw = self.c[m - 1][hist] if m - 1 > 1 or hist[0] != BOS else sum(self.c[2][(hist[0], x)] for x in self.follow[2][hist]), self.c[m][hist + (w,)]
        if self.method == "mle":
            return chw / ch if ch else 0.0
        if self.method == "addk":
            return (chw + self.k) / (ch + self.k * V)
        lower = self._p(w, hist[1:])                                    # interpolated Kneser-Ney
        if ch == 0:
            return lower
        return max(chw - self.d, 0) / ch + self.d * len(self.follow[m][hist]) / ch * lower

    def logprob(self, sent):
        toks = [BOS] * (self.n - 1) + list(sent) + [EOS]
        total = 0.0
        for i in range(self.n - 1, len(toks)):
            p = self.prob(toks[i], tuple(toks[max(0, i - self.n + 1):i]))
            if p <= 0:
                return float("-inf")
            total += math.log2(p)
        return total

    def perplexity(self, sents):
        lp = sum(self.logprob(s) for s in sents)
        n = sum(len(s) + 1 for s in sents)
        return float("inf") if lp == float("-inf") else 2 ** (-lp / n)
