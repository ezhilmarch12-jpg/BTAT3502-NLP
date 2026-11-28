"""BhashaSetu — subject–verb agreement check with a feature grammar (Week 5, PI-2)."""
from nltk.grammar import FeatureGrammar
from nltk.parse import FeatureChartParser

AGREEMENT_GRAMMAR = '''
% start S
S -> NP[NUM=?n] VP[NUM=?n] | Wh V[NUM=?n] NP[NUM=?n]
NP[NUM=?n] -> Det[NUM=?n] N[NUM=?n] | Det[NUM=?n] Adj N[NUM=?n]
VP[NUM=?n] -> V[NUM=?n] Adj | V[NUM=?n] NP
Wh -> 'when' | 'where'
Det[NUM=sg] -> 'this' | 'a'
Det[NUM=pl] -> 'these'
Det -> 'the' | 'my'
Adj -> 'final' | 'semester' | 'hostel' | 'ready' | 'due' | 'out'
N[NUM=sg] -> 'exam' | 'result' | 'fee' | 'form' | 'library'
N[NUM=pl] -> 'exams' | 'results' | 'fees' | 'forms'
V[NUM=sg] -> 'is' | 'was'
V[NUM=pl] -> 'are' | 'were'
'''
_PARSER = FeatureChartParser(FeatureGrammar.fromstring(AGREEMENT_GRAMMAR))
_WORDS = {str(p.rhs()[0]) for p in _PARSER.grammar().productions() if p.is_lexical()}


def check_agreement(sentence: str) -> str:
    """'ok', 'agreement error', or 'not covered' (a word or structure outside the grammar)."""
    words = [w.strip("?.!,").lower() for w in sentence.split()]
    if any(w not in _WORDS for w in words):
        return "not covered"
    if any(True for _ in _PARSER.parse(words)):
        return "ok"
    # try flipping the verb's number: if that parses, the error is agreement
    flip = {"is": "are", "are": "is", "was": "were", "were": "was"}
    if any(True for _ in _PARSER.parse([flip.get(w, w) for w in words])):
        return "agreement error"
    return "not covered"
