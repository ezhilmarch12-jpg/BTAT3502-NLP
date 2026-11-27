"""BhashaSetu — text normalization (Week 1, PI-1).

Shared first step for every BhashaSetu module: detect the script,
normalize Unicode, and split text into tokens for English and Telugu.
"""
import re
import unicodedata

import nltk
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
from indicnlp.tokenize import indic_tokenize

_TE = IndicNormalizerFactory().get_normalizer("te")


def detect_script(text: str) -> str:
    """Return 'te' if any Telugu letter (U+0C00–U+0C7F) is present, else 'en'."""
    return "te" if any("\u0C00" <= ch <= "\u0C7F" for ch in text) else "en"


def normalize_text(text: str) -> str:
    """NFC-normalize; lower-case English or Indic-normalize Telugu; squeeze spaces."""
    text = unicodedata.normalize("NFC", text)
    text = _TE.normalize(text) if detect_script(text) == "te" else text.lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Normalize, then tokenize with the right tokenizer for the script."""
    text = normalize_text(text)
    if detect_script(text) == "te":
        return indic_tokenize.trivial_tokenize(text, lang="te")
    return nltk.word_tokenize(text)
