"""BhashaSetu — locate the gap of an English wh-question with gap threading (Week 8, PI-3)."""
import nltk

_AUX = {"did", "do", "does", "can", "could", "will", "would", "should"}
_WH = {"who", "whom", "what", "which"}


def _np(tags, i, gin):
    """Yield (j, gout, text) for NPs starting at i: pronoun/name, (det) (adj)* noun+, or the gap."""
    if i < len(tags) and tags[i][1] in ("PRP", "NNP"):
        yield i + 1, gin, tags[i][0]
    j = i
    if j < len(tags) and tags[j][1] in ("DT", "PRP$"):
        j += 1
    while j < len(tags) and tags[j][1] == "JJ":
        j += 1
    k = j
    while k < len(tags) and tags[k][1].startswith("NN"):
        k += 1
    for end in range(j + 1, k + 1):                       # every possible end: 'the student' or 'the student submit'
        yield end, gin, " ".join(w for w, _ in tags[i:end])
    if gin == "NP":
        yield i, None, "GAP"


def locate_gap(question: str):
    """Return {'filler', 'gap_index', 'after', 'role'} or None if no gap analysis applies."""
    # tag the ORIGINAL text: lower-casing makes the tagger read 'ravi' and 'i' as verbs
    tags = [(w, "PRP" if w == "i" else t) for w, t in nltk.pos_tag(nltk.word_tokenize(question)) if w not in "?.!"]
    low = [w.lower() for w, _ in tags]
    if len(tags) < 4 or low[0] not in _WH or low[1] not in _AUX:
        return None
    for j, _, subj in _np(tags, 2, None):                 # subject: the gap is not allowed here
        if j >= len(tags) or tags[j][1] in ("DT", "IN", "TO"):
            continue
        verb = tags[j][0]                                 # after AUX + subject comes a base verb, whatever its tag
        for k, g2, obj in _np(tags, j + 1, "NP"):          # object: may be the gap
            rest = tags[k:]
            if rest and rest[0][1] in ("IN", "TO"):
                for m, g3, pobj in _np(tags, k + 1, g2):
                    if m == len(tags) and g3 is None:
                        role = "object" if obj == "GAP" else f"object of '{rest[0][0]}'"
                        gap_i = j + 1 if obj == "GAP" else k + 1
                        return {"filler": low[0], "gap_index": gap_i, "after": tags[gap_i - 1][0], "role": role}
            if k == len(tags) and g2 is None:
                return {"filler": low[0], "gap_index": j + 1, "after": verb, "role": "object"}
    return None
