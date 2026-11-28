"""BhashaSetu — sentence splitting, POS tagging and NER (Week 2, PI-1)."""
import os
import pickle
import random
import re

import nltk
from nltk.corpus import indian

from bhashasetu.pipeline.normalize import detect_script, normalize_text, tokenize

_CACHE = os.path.join(os.path.dirname(__file__), "_telugu_tagger.pkl")


def split_sentences(text: str) -> list[str]:
    """Split English with Punkt; split Telugu on . ? ! and the danda (।)."""
    text = normalize_text(text) if detect_script(text) == "te" else text.strip()
    if detect_script(text) == "te":
        return [s.strip() for s in re.split(r"(?<=[.?!।])\s+", text) if s.strip()]
    return nltk.sent_tokenize(text)


def _telugu_tagger():
    """Bigram → unigram → NN backoff tagger trained on NLTK's indian/telugu.pos (cached)."""
    if os.path.exists(_CACHE):
        with open(_CACHE, "rb") as f:
            return pickle.load(f)
    sents = list(indian.tagged_sents("telugu.pos"))
    random.Random(42).shuffle(sents)
    t0 = nltk.DefaultTagger("NN")
    t1 = nltk.UnigramTagger(sents, backoff=t0)
    tagger = nltk.BigramTagger(sents, backoff=t1)
    with open(_CACHE, "wb") as f:
        pickle.dump(tagger, f)
    return tagger


def pos_tag(text: str) -> list[tuple[str, str]]:
    """Tokenize and POS-tag English (Penn tags) or Telugu (ILPOST-style tags)."""
    toks = tokenize(text)
    if detect_script(text) == "te":
        return _telugu_tagger().tag(toks)
    return nltk.pos_tag(toks)


def ner(text: str) -> list[tuple[str, str]]:
    """English named entities as (entity, type); Telugu returns [] until a later increment."""
    if detect_script(text) == "te":
        return []
    tree = nltk.ne_chunk(nltk.pos_tag(nltk.word_tokenize(text)))
    return [(" ".join(w for w, _ in st.leaves()), st.label()) for st in tree if hasattr(st, "label")]
