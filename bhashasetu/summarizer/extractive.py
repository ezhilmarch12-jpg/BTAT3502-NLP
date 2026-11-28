"""BhashaSetu — extractive summarization (TextRank) and ROUGE-N (Week 13, PI-5)."""
import math
from collections import Counter

import networkx as nx
import nltk
from nltk.corpus import stopwords

_STOP = set(stopwords.words("english"))


def _words(s):
    return [w.lower() for w in nltk.word_tokenize(s) if w.isalnum() and w.lower() not in _STOP]


def summarize(text: str, k: int = 2, method: str = "luhn") -> str:
    """k sentences in original order. method: 'luhn' (frequency), 'textrank' (centrality) or 'lead' (first k)."""
    sents = nltk.sent_tokenize(text)
    if len(sents) <= k or method == "lead":
        return " ".join(sents[:k])
    if method == "luhn":
        freq = Counter(w for s in sents for w in _words(s))
        score = {i: sum(freq[w] for w in _words(s)) / max(len(_words(s)), 1) for i, s in enumerate(sents)}
        return " ".join(sents[i] for i in sorted(sorted(score, key=score.get, reverse=True)[:k]))
    bags = [set(_words(s)) for s in sents]
    G = nx.Graph()
    G.add_nodes_from(range(len(sents)))
    for i in range(len(sents)):
        for j in range(i + 1, len(sents)):
            inter = len(bags[i] & bags[j])
            if inter:
                G.add_edge(i, j, weight=inter / (math.log(len(bags[i]) + 1) + math.log(len(bags[j]) + 1)))
    rank = nx.pagerank(G, weight="weight")
    keep = sorted(sorted(rank, key=rank.get, reverse=True)[:k])
    return " ".join(sents[i] for i in keep)


def rouge_n(candidate: str, reference: str, n: int = 1) -> dict:
    """ROUGE-N precision, recall and F1 (stop words removed)."""
    grams = lambda t: Counter(tuple(_words(t)[i:i + n]) for i in range(len(_words(t)) - n + 1))
    c, r = grams(candidate), grams(reference)
    ov = sum((c & r).values())
    P, R = ov / max(sum(c.values()), 1), ov / max(sum(r.values()), 1)
    return {"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0}
