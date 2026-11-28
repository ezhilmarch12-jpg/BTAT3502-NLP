"""BhashaSetu — bilingual BM25 search with query translation and result merging (Week 14, PI-5)."""
import math
import re
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from bhashasetu.mt.query_translate import translate_query
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import detect_script, normalize_text

_STOP_EN, _PORTER = set(stopwords.words("english")), PorterStemmer()
_STOP_TE = {normalize_text(w) for w in ["ఎప్పుడు", "ఎక్కడ", "ఎంత", "ఏమిటి", "ఉంది", "కోసం", "నుండి", "వరకు"]}


_SYN = {"examination": "exam", "examinations": "exam", "exams": "exam"}


def preprocess(text: str) -> list[str]:
    if detect_script(text) == "te":
        toks = [normalize_text(t) for t in text.replace(".", " ").split()]
        return [analyse_te(t)[0] for t in toks if t not in _STOP_TE and re.search("[\u0C05-\u0C39]", t)]
    toks = [t.lower() for t in nltk.word_tokenize(text.replace("-", " ")) if t.isalnum()]
    return [_PORTER.stem(_SYN.get(t, t)) for t in toks if t not in _STOP_EN]


class BilingualSearch:
    """BM25 over (id, lang, text) documents; Telugu queries search Telugu docs directly and English docs via translation."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = {d: (lang, text) for d, lang, text in docs}
        self.terms = {d: preprocess(text) for d, (lang, text) in self.docs.items()}
        self.df = Counter(t for ts in self.terms.values() for t in set(ts))
        self.N, self.k1, self.b = len(docs), k1, b
        self.avgdl = sum(len(t) for t in self.terms.values()) / max(len(docs), 1)

    def _bm25(self, q_terms, lang):
        out = {}
        for d, ts in self.terms.items():
            if self.docs[d][0] != lang:
                continue
            tf, dl, s = Counter(ts), len(ts), 0.0
            for t in q_terms:
                if t in tf:
                    idf = math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                out[d] = s
        return out

    @staticmethod
    def _norm(scores):
        """Divide by the list's best score (min–max would drop each list's weakest match to 0)."""
        if not scores:
            return {}
        hi = max(scores.values())
        return {d: s / hi for d, s in scores.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[str, float, str]]:
        """[(doc_id, merged score, text)] for the top-k documents in any language."""
        if detect_script(query) == "te":
            parts = [self._bm25(preprocess(query), "te"), self._bm25(preprocess(" ".join(translate_query(query))), "en")]
        else:
            parts = [self._bm25(preprocess(query), "en")]
        merged = {}
        for p in parts:
            merged.update(self._norm(p))
        top = sorted(merged.items(), key=lambda x: -x[1])[:k]
        return [(d, round(s, 3), self.docs[d][1]) for d, s in top]
