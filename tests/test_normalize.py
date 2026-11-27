"""Tests for bhashasetu.pipeline.normalize (Week 1, PI-1)."""
import nltk
import pytest

nltk.download("punkt_tab", quiet=True)

from bhashasetu.pipeline.normalize import detect_script, normalize_text, tokenize


def test_detect_script():
    assert detect_script("పరీక్ష తేదీ ఎప్పుడు?") == "te"
    assert detect_script("When is the exam?") == "en"


def test_normalize_english():
    assert normalize_text("  Hall   TICKET ") == "hall ticket"


def test_normalize_telugu_zwnj():
    # same word typed with and without a zero-width non-joiner
    assert normalize_text("స్కాలర్‌షిప్") == normalize_text("స్కాలర్షిప్")


@pytest.mark.parametrize("text, expected", [
    ("When is the exam?", ["when", "is", "the", "exam", "?"]),
    ("ఫీజు ఎంత?", ["ఫీజు", "ఎంత", "?"]),
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected
