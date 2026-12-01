"""Tab 7 — Language Translator (Unit V, Weeks 12–13): English ↔ Telugu / Hindi with three methods side by side —
rules (dictionary + reordering), statistical word alignment (IBM Model 1) and an optional neural model —
plus an Anusaraka-style layered output and BLEU scores."""
import json
import re

import nltk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from bhashasetu.mt.anusaraka import TE_EN as PKG_TE_EN
from bhashasetu.mt.ibm1 import PARALLEL as TE_PARALLEL, IBMModel1
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import normalize_text
from studio.common import asset, clean_text, concept_box, esc, heatmap_html, note, table_html, try_this

DIRECTIONS = ["English → Telugu", "Telugu → English", "English → Hindi", "Hindi → English"]
SAMPLES = [
    ["English → Telugu", "where is the library", "లైబ్రరీ ఎక్కడ ఉంది"],
    ["English → Telugu", "Ravi reads a book in the library", "రవి లైబ్రరీలో పుస్తకం చదువుతాడు"],
    ["English → Telugu", "Priya paid the fee yesterday", "ప్రియ నిన్న ఫీజు చెల్లించింది"],
    ["English → Telugu", "the students go to Hyderabad tomorrow", "విద్యార్థులు రేపు హైదరాబాద్‌కు వెళ్తారు"],
    ["English → Telugu", "how much is the hostel fee", "హాస్టల్ ఫీజు ఎంత"],
    ["Telugu → English", "రవి లైబ్రరీలో పుస్తకం చదువుతాడు", "Ravi reads a book in the library"],
    ["Telugu → English", "పరీక్ష ఫీజు ఎంత", "how much is the exam fee"],
    ["English → Hindi", "Ravi reads a book in the library", "रवि पुस्तकालय में किताब पढ़ता है"],
    ["English → Hindi", "Priya writes a letter with a pen", "प्रिया पेन से पत्र लिखती है"],
    ["Hindi → English", "छात्रावास कहाँ है", "where is the hostel"],
]

DICTS = {lang: json.load(open(asset(f"dict_en_{lang}.json"), encoding="utf-8")) for lang in ("te", "hi")}
_EV = json.load(open(asset("english_verbs.json"), encoding="utf-8"))
EN_FORMS, GENDER = _EV["forms"], _EV["gender"]
HI_FEM = {"bus", "exam", "book", "date", "class", "scholarship", "priya", "language"}
EN_VERB = {}                                   # English form -> (lemma, tense)
for lemma, (s3, past) in EN_FORMS.items():
    EN_VERB[lemma], EN_VERB[s3] = (lemma, "present"), (lemma, "present")
    EN_VERB.setdefault(past, (lemma, "past"))
AUX = {"is", "are", "am", "was", "were", "do", "does", "did", "can", "will"}
ARTICLES = {"a", "an", "the"}
TIME_WORDS = {"today", "tomorrow", "yesterday", "morning"}
MULTI = ["how much", "hall ticket"]
TE_END = {"1sg": "ాను", "1pl": "ాము", "2": "ారు", "3m": "ాడు", "3f": "ుంది", "3n": "ుంది", "3pl": "ారు", "3h": "ారు"}
TE_PAST_END = {"1sg": "ాను", "1pl": "ాము", "2": "ారు", "3m": "ాడు", "3f": "ింది", "3n": "ింది", "3pl": "ారు", "3h": "ారు"}
HI_END = {"1sg": "ता हूँ", "1pl": "ते हैं", "2": "ते हैं", "3m": "ता है", "3f": "ती है", "3n": "ता है", "3pl": "ते हैं", "3h": "ते हैं"}
VIRAMA, ZWNJ = "్", "‌"
LANG_NAME = {"te": "Telugu", "hi": "Hindi", "en": "English"}

RULES = {
    "R1": "Drop English articles (a, an, the) — Telugu and Hindi have none.",
    "R2": "Drop auxiliary verbs (is, does, can …); keep a copula only where the target language needs one.",
    "R3": "Prepositions become postpositions: ‘in the library’ → ‘library-in’.",
    "R4": "SVO → SOV: the verb moves to the end of the sentence.",
    "R5": "Question words stay in place (wh-in-situ): they go just before the verb, not at the start.",
    "R6": "The verb ending agrees with the subject’s person, number and gender.",
    "R7": "Telugu attaches case endings to the noun (with ZWNJ after a final virama: హైదరాబాద్‌కు).",
    "R8": "Copula: Telugu uses ఉంది only for ‘where … is’; Hindi always ends with है / हैं.",
    "R9": "Hindi drops ‘to’ after verbs of motion (हैदराबाद जाते हैं).",
    "B1": "Split each word into stem + suffix and look the stem up in the dictionary.",
    "B2": "Suffixes and postpositions become English prepositions placed before the noun.",
    "B3": "SOV → SVO: the final verb moves after the subject and agrees with it.",
    "B4": "Questions: the question word moves to the front with ‘is/are’ or ‘does/do’.",
    "B5": "Add ‘the’ before common nouns (Indian languages have no articles).",
}


# ----------------------------------------------------------------------------------------------- English → X
def _tokens(sentence):
    t = " ".join(w.lower() for w in re.findall(r"[A-Za-z]+", sentence))
    for m in MULTI:
        t = t.replace(m, m.replace(" ", "_"))
    return [w.replace("_", " ") for w in t.split()]


def _person(np_words, D):
    """Person/number/gender of the subject: from a pronoun, or from the head noun (names and people have a gender)."""
    for w in np_words:
        if w in D["pronouns"]:
            return D["pronouns"][w][1]
    nouns = [w for w in np_words if w in D["nouns"]]
    g = GENDER.get(nouns[-1]) if nouns else None
    return {"m": "3m", "f": "3f", "h": "3h", "pl": "3pl"}.get(g, "3n")


def _word(w, D):
    for k in ("nouns", "adjectives", "wh"):
        if w in D[k]:
            return D[k][w]
    if w in D["pronouns"]:
        return D["pronouns"][w][0]
    return f"[{w}]"


def _attach(word, suffix):
    """Join a Telugu case ending: స్నేహితుడు+కు → స్నేహితుడికి, విద్యార్థి+కు → విద్యార్థికి, హైదరాబాద్+కు → హైదరాబాద్‌కు."""
    if word.endswith("డు"):
        word, suffix = word[:-1] + "ి", ("కి" if suffix == "కు" else suffix)
    elif suffix == "కు" and word.endswith(("ి", "ీ")):
        suffix = "కి"
    return word + (ZWNJ if word.endswith(VIRAMA) else "") + suffix


def en_to_x(sentence: str, lang: str) -> dict:
    """Rule-based English → Telugu/Hindi. Returns the three Anusaraka-style layers and the rules used."""
    D = DICTS[lang]
    toks = _tokens(sentence)
    used = []
    layer1 = [(w, "∅" if w in ARTICLES or w in AUX else (D["postpositions"][w][0] if w in D["postpositions"] else
                                                          _verb_gloss(w, D, lang) if w in EN_VERB else _word(w, D))) for w in toks]
    if any(w in ARTICLES for w in toks):
        used.append("R1")
    wh = toks[0] if toks and toks[0] in D["wh"] else None
    rest = toks[1:] if wh else toks[:]
    plural_cop = any(w in {"are", "were"} for w in rest)
    if any(w in AUX for w in rest):
        used.append("R2")
    rest = [w for w in rest if w not in AUX and w not in ARTICLES]
    vi = next((i for i, w in enumerate(rest) if w in EN_VERB), None)
    subj, after = (rest[:vi], rest[vi + 1:]) if vi is not None else (rest, [])
    verb = EN_VERB[rest[vi]] if vi is not None else None
    # split what follows the verb into object, time words and prepositional phrases
    obj, times, pps, cur = [], [], [], None
    for w in after:
        if w in D["postpositions"]:
            cur = [w, []]
            pps.append(cur)
        elif w in TIME_WORDS:
            times.append(w)
        elif cur is not None:
            cur[1].append(w)
        else:
            obj.append(w)
    times += [w for w in subj if w in TIME_WORDS]
    subj = [w for w in subj if w not in TIME_WORDS]
    np = lambda ws: " ".join(_word(w, D) for w in ws)
    pp_out, pp_reord = [], []
    for p, ws in pps:
        target, how = D["postpositions"][p]
        if not ws:
            continue
        nwords = np(ws)
        if lang == "hi" and p == "to" and verb and verb[0] in ("go", "come"):
            pp_out.append(nwords)
            used.append("R9")
        elif lang == "hi" and p == "with" and (ws[-1] in GENDER or ws[-1] in D["pronouns"]):
            pp_out.append(nwords + " के साथ")
        elif how == "attach":
            pp_out.append(_attach(nwords, target))
            used.append("R7")
        else:
            pp_out.append(nwords + " " + target)
        pp_reord.append(nwords + " +" + target)
    if pps:
        used.append("R3")
    person = _person(subj, D)
    if verb:
        used += ["R4", "R6"]
        vform, past_note = _conjugate(verb, person, lang, subj)
    else:
        vform, past_note = _copula(wh, person, plural_cop, lang, subj), None
        if vform:
            used.append("R8")
    if wh:
        used.append("R5")
    order = [np(subj)] + [np([t]) for t in times] + pp_out + ([np(obj)] if obj else []) + ([D["wh"][wh]] if wh else []) + ([vform] if vform else [])
    reord = [np(subj)] + [np([t]) for t in times] + pp_reord + ([np(obj)] if obj else []) + ([D["wh"][wh]] if wh else []) + \
            ([f"{verb[0]}→{_verb_gloss(verb[0], D, lang)}"] if verb else [])
    fluent = clean_text(" ".join(x for x in order if x))
    return {"output": fluent, "layer1": layer1, "layer2": " ".join(x for x in reord if x), "rules": list(dict.fromkeys(used)),
            "warning": past_note, "unknown": [w for w, g in layer1 if g.startswith("[")]}


def _verb_gloss(w, D, lang):
    lemma = EN_VERB[w][0]
    v = D["verbs"].get(lemma)
    return (v["stem"] + "-") if v else f"[{lemma}]"


def _conjugate(verb, person, lang, subj):
    lemma, tense = verb
    v = DICTS[lang]["verbs"].get(lemma)
    if not v:
        return f"[{lemma}]", None
    if lang == "te":
        if tense == "past":
            if person in ("3f", "3n") and "past3f" in v:
                return v["past3f"], None
            return v["past"] + TE_PAST_END[person], None
        return v["stem"] + v["m"] + TE_END[person], None
    end = HI_END[person]
    if person in ("3m", "3n") and subj and [w for w in subj if w in DICTS["hi"]["nouns"]][-1:] and \
            [w for w in subj if w in DICTS["hi"]["nouns"]][-1] in HI_FEM:
        end = HI_END["3f"]
    form = v["stem"] + end
    warn = "Hindi past tense is not implemented: the verb is shown in the present tense (a good mini-project!)." if tense == "past" else None
    return form, warn


def _copula(wh, person, plural, lang, subj):
    pl = plural or person == "3pl"
    if lang == "te":
        return ("ఉన్నాయి" if pl else "ఉంది") if wh == "where" else ""
    return "हैं" if pl else "है"


# ----------------------------------------------------------------------------------------------- X → English
def _reverse(lang):
    D = DICTS[lang]
    rev = {}
    for k in ("nouns", "adjectives"):
        for en, x in D[k].items():
            rev.setdefault(normalize_text(x) if lang == "te" else x, en)
    if lang == "te":
        for x, en in PKG_TE_EN.items():
            rev.setdefault(x, en.split(".")[0])
    return rev


REV = {lang: _reverse(lang) for lang in ("te", "hi")}
REV_WH = {lang: {normalize_text(x) if lang == "te" else x: en for en, x in DICTS[lang]["wh"].items()} for lang in ("te", "hi")}
REV_PRON = {lang: {normalize_text(x[0]) if lang == "te" else x[0]: (en, x[1]) for en, x in DICTS[lang]["pronouns"].items()} for lang in ("te", "hi")}
TE_VERB_FORMS = {}
for lemma, v in DICTS["te"]["verbs"].items():
    for p, e in TE_END.items():
        TE_VERB_FORMS.setdefault(normalize_text(v["stem"] + v["m"] + e), (lemma, p, "present"))
    for p, e in TE_PAST_END.items():
        TE_VERB_FORMS.setdefault(normalize_text(v["past"] + e), (lemma, p, "past"))
    if "past3f" in v:
        TE_VERB_FORMS.setdefault(normalize_text(v["past3f"]), (lemma, "3f", "past"))
SUFFIX_PREP = {"LOC": "in", "LOC.GEN": "in", "DAT": "to", "INS": "with", "ABL": "from", "ON": "on", "PL.LOC": "in", "PL.DAT": "to",
               "PL.INS": "with"}
TE_POST = {normalize_text(x[0]): en for en, x in DICTS["te"]["postpositions"].items() if x[1] == "separate"}
HI_POST = {"में": "in", "को": "to", "से": "from", "पर": "on", "के लिए": "for", "के बारे में": "about", "के साथ": "with"}
NAMES = {"ravi", "priya", "hyderabad", "chittoor", "india", "telugu", "english"}
INSTRUMENTS = {"pen", "spoon", "computer", "bus"}
COMPOUND = {"exam", "hostel", "semester", "bus", "scholarship", "fee", "library", "hall", "tuition", "last", "new", "final",
            "first", "good", "big", "my", "our", "your", "his", "her", "their", "this", "that", "two", "three"}
PLACES = {"hyderabad", "chittoor", "india", "library", "college", "office", "hostel", "city"}
PLURAL = {"student": "students", "book": "books", "exam": "exams", "fee": "fees", "result": "results"}


def _en_verb(lemma, person, tense):
    s3, past = EN_FORMS[lemma]
    if tense == "past":
        return past
    return s3 if person in ("3m", "3f", "3n") else lemma


def _np_en(words):
    """Add 'the' before a common noun phrase (B5)."""
    if not words:
        return ""
    if words[0] in NAMES or words[0] in {"i", "we", "you", "he", "she", "it", "they", "my", "our", "your", "his", "her", "their", "this", "that"} \
            or words[0].startswith("["):
        return " ".join(words)
    return "the " + " ".join(words)


def x_to_en(sentence: str, lang: str) -> dict:
    """Rule-based Telugu/Hindi → English, unit by unit (noun phrases with their postpositions, then the verb)."""
    text = clean_text(sentence).rstrip("?.!।")
    used, layer1 = ["B1"], []
    units, times, verb, wh, copula = [], [], None, None, False
    toks = text.split()
    if lang == "hi":                                 # join multi-word postpositions and verb groups
        joined, i = [], 0
        while i < len(toks):
            three, two = " ".join(toks[i:i + 3]), " ".join(toks[i:i + 2])
            if three in HI_POST:
                joined.append(three); i += 3
            elif two in HI_POST or (i + 1 < len(toks) and toks[i + 1] in {"है", "हैं", "हूँ"} and re.search("(ता|ती|ते)$", toks[i])):
                joined.append(two); i += 2
            else:
                joined.append(toks[i]); i += 1
        toks = joined
    for raw in toks:
        w = normalize_text(raw) if lang == "te" else raw
        if w in REV_WH[lang]:
            wh = REV_WH[lang][w]; layer1.append((raw, "", wh)); continue
        if lang == "te" and w in TE_VERB_FORMS:
            verb = TE_VERB_FORMS[w]; layer1.append((raw, "verb", f"{verb[0]}.{verb[2]}.{verb[1]}")); continue
        if lang == "hi" and re.search("(ता|ती|ते) (है|हैं|हूँ)$", w):
            stem = re.sub("(ता|ती|ते) (है|हैं|हूँ)$", "", w)
            lemma = next((en for en, v in DICTS["hi"]["verbs"].items() if v["stem"] == stem), None)
            agr = "3f" if " ती " in f" {w} " or "ती " in w else ("1sg" if w.endswith("हूँ") else ("3pl" if w.endswith("हैं") else "3m"))
            verb = (lemma or f"[{stem}]", agr, "present"); layer1.append((raw, "verb", f"{verb[0]}.present.{agr}")); continue
        if w in {"ఉంది", "ఉన్నాయి", "है", "हैं"}:
            copula = "are" if w in {"ఉన్నాయి", "हैं"} else "is"; layer1.append((raw, "", "is/there")); continue
        if (lang == "te" and w in TE_POST) or (lang == "hi" and w in HI_POST):
            prep = TE_POST.get(w) if lang == "te" else HI_POST[w]
            if units:
                last = units[-1]
                if lang == "hi" and w == "से" and last["words"][-1] in INSTRUMENTS:
                    prep = "with"
                if len(last["words"]) > 1:                  # the postposition belongs to the last noun only
                    units.append({"words": [last["words"].pop()], "prep": prep, "person": None, "open": False})
                else:
                    last["prep"], last["open"] = prep, False
            layer1.append((raw, "postposition", prep)); used.append("B2"); continue
        if lang == "hi" and w in {"का", "की", "के"}:
            layer1.append((raw, "genitive", "of")); continue
        if w in REV_PRON[lang]:
            en, p = REV_PRON[lang][w]
            units.append({"words": [en], "prep": None, "person": p}); layer1.append((raw, "", en)); continue
        en, prep, morph = REV[lang].get(w), None, ""
        if en is None and lang == "te":
            stem, sufs = analyse_te(w)
            en = REV["te"].get(stem)
            morph = stem + ("+" + "+".join(sufs) if sufs else "")
            if sufs:
                prep = SUFFIX_PREP.get(sufs[-1])
                if prep:
                    used.append("B2")
        en = en or f"[{raw}]"
        layer1.append((raw, morph, en + (f" ({prep})" if prep else "")))
        if en in TIME_WORDS:
            times.append(en); continue
        # consecutive bare nouns form one noun phrase (హాస్టల్ ఫీజు = hostel fee)
        if units and units[-1]["prep"] is None and not prep and units[-1].get("open", True) and units[-1]["words"][-1] in COMPOUND:
            units[-1]["words"].append(en)
        else:
            units.append({"words": [en], "prep": prep, "person": None})
        if prep:
            units[-1]["open"] = False
    out = []
    plain = [u for u in units if not u["prep"]]
    pps = [u for u in units if u["prep"]]
    if verb:
        used += ["B3"]
        subj = plain[0] if plain else {"words": ["[someone]"], "person": "3n"}
        objs = plain[1:]
        if verb[1] == "3pl" and not subj.get("person") and subj["words"][-1] in PLURAL:
            subj["words"][-1] = PLURAL[subj["words"][-1]]            # the verb ending shows the subject is plural
        if verb[0] in ("go", "come"):                                  # bare destination after a motion verb → 'to X'
            for o in list(objs):
                if o["words"][-1] in PLACES:
                    objs.remove(o)
                    pps.insert(0, {"words": o["words"], "prep": "to"})
        person = subj.get("person") or ({"m": "3m", "f": "3f", "h": "3h", "pl": "3pl"}.get(GENDER.get(subj["words"][-1]), "3n"))
        if lang == "te" and verb[1] and not subj.get("person"):
            person = verb[1]
        if lang == "hi" and not subj.get("person"):
            person = verb[1] if verb[1] != "3m" else person if person != "3n" else "3m"
        lemma = verb[0]
        if lemma.startswith("["):
            vform = lemma
        elif wh:
            used.append("B4")
            aux = {"past": "did"}.get(verb[2], "does" if person in ("3m", "3f", "3n") else "do")
            vform = None
            out = [wh, aux, _np_en(subj["words"]), lemma]
        else:
            vform = _en_verb(lemma, person if person in ("3m", "3f", "3n") else "pl", verb[2])
        if not out:
            out = [_np_en(subj["words"]), vform]
        out += [_np_en(o["words"]) for o in objs] + [f"{u['prep']} {_np_en(u['words'])}" for u in pps]
    else:
        nouns = " ".join(_np_en(u["words"]) for u in plain)
        cop = copula or ("are" if plain and plain[-1]["words"][-1].endswith("s") and plain[-1]["words"][-1] != "bus" else "is")
        if wh:
            used.append("B4")
            out = [wh, cop, nouns] + [f"{u['prep']} {_np_en(u['words'])}" for u in pps]
        else:
            out = [nouns, cop] + [f"{u['prep']} {_np_en(u['words'])}" for u in pps]
    out += times
    used.append("B5")
    layer2 = " | ".join(" ".join(u["words"]) + (f" ({u['prep']})" if u["prep"] else "") for u in units) + \
             (f" | {wh}" if wh else "") + (f" | VERB {verb[0]}" if verb else "") + (f" | TIME {' '.join(times)}" if times else "")
    out_s = " ".join(x for x in out if x)
    out_s = " ".join(w.capitalize() if w in NAMES else w for w in out_s.split())
    return {"output": out_s[:1].upper() + out_s[1:] if out_s else "", "layer1": layer1, "layer2": layer2,
            "rules": list(dict.fromkeys(used)), "warning": None, "unknown": [w for w, _, g in layer1 if str(g).startswith("[")]}


# ----------------------------------------------------------------------------------------------- statistics
_HI_PARALLEL = [tuple(l.split("\t")) for l in open(asset("parallel_hi_en.tsv"), encoding="utf-8").read().strip().split("\n")]
_IBM = {"te": IBMModel1([(normalize_text(f), e) for f, e in TE_PARALLEL], iterations=15), "hi": IBMModel1(_HI_PARALLEL, iterations=15)}
PARALLEL = {"te": TE_PARALLEL, "hi": _HI_PARALLEL}


def alignment(x_sentence: str, en_sentence: str, lang: str):
    """t(e | f) from IBM Model 1 for every (English word, Telugu/Hindi word) pair of the two sentences."""
    model = _IBM[lang]
    fs = [normalize_text(w) if lang == "te" else w for w in clean_text(x_sentence).rstrip("?.!।").split()]
    es = [w.lower() for w in re.findall(r"[A-Za-z]+", en_sentence)]
    matrix = []
    for f in fs:
        lookup = f if any(f in model.t[e] for e in model.t if e in es) else (analyse_te(f)[0] if lang == "te" else f)
        matrix.append([model.t[e][lookup] if (e in model.t and lookup in model.t[e]) else 0.0 for e in es])
    return fs, es, matrix


def bleu(hyp: str, ref: str) -> float:
    h = re.findall(r"\w+", clean_text(hyp).lower())
    r = re.findall(r"\w+", clean_text(ref).lower())
    if not h or not r:
        return 0.0
    n = min(4, len(r), len(h))
    return sentence_bleu([r], h, weights=tuple([1 / n] * n), smoothing_function=SmoothingFunction().method1)


# ----------------------------------------------------------------------------------------------- neural (optional)
_NMT = {"pipe": None, "error": None}
NLLB = {"en": "eng_Latn", "te": "tel_Telu", "hi": "hin_Deva"}


def neural_translate(text: str, src: str, tgt: str) -> str | None:
    if _NMT["pipe"] is None and _NMT["error"] is None:
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            name = "facebook/nllb-200-distilled-600M"
            _NMT["pipe"] = (AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name))
        except Exception as e:
            _NMT["error"] = str(e)[:300]
    if _NMT["pipe"] is None:
        return None
    tok, model = _NMT["pipe"]
    tok.src_lang = NLLB[src]
    enc = tok(text, return_tensors="pt")
    out = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB[tgt]), max_new_tokens=60)
    return tok.batch_decode(out, skip_special_tokens=True)[0]


def langs(direction: str):
    a, b = direction.split(" → ")
    code = {"English": "en", "Telugu": "te", "Hindi": "hi"}
    return code[a], code[b]


def translate(sentence: str, direction: str) -> dict:
    src, tgt = langs(direction)
    return en_to_x(sentence, tgt) if src == "en" else x_to_en(sentence, src)


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Language Translator — three ways to translate", "Unit V", "Weeks 12–13",
                        "<b>Rule-based MT</b> uses a bilingual dictionary plus rules that reorder words (English is "
                        "Subject–Verb–Object, Telugu and Hindi are Subject–Object–Verb). <b>Statistical MT</b> learns which words "
                        "translate each other from parallel sentences — <b>IBM Model 1</b> does this with the EM algorithm. "
                        "<b>Neural MT</b> learns everything from millions of sentence pairs. The <b>Anusaraka</b> approach shows "
                        "the translation in layers so a reader can see how each word was handled. <b>BLEU</b> scores a translation "
                        "by counting how many of its word sequences also appear in a human reference (0 – 1, higher is better)."))
    with gr.Row():
        direction = gr.Dropdown(DIRECTIONS, value=DIRECTIONS[0], label="Direction", scale=1)
        src = gr.Textbox(label="Sentence to translate", value=SAMPLES[1][1], scale=3)
        ref = gr.Textbox(label="Reference translation (for BLEU)", value=SAMPLES[1][2], scale=3)
    gr.Examples(SAMPLES, inputs=[direction, src, ref], label="Samples (the dictionary is small — use its words)")
    tbtn = gr.Button("Translate ▶", variant="primary", size="lg")
    with gr.Row():
        with gr.Column():
            gr.Markdown("#### (a) Rules: dictionary + reordering")
            rule_out = gr.HTML()
        with gr.Column():
            gr.Markdown("#### (b) Statistical word alignment (IBM Model 1)")
            align_out = gr.HTML()
        with gr.Column():
            gr.Markdown("#### (c) Neural MT (NLLB-200, optional)")
            nbtn = gr.Button("Load model and translate (≈2.5 GB, first time only)")
            neural_out = gr.HTML(note("Optional: needs internet and about 3 GB of RAM (fine in Colab).", "info"))
    gr.Markdown("### Anusaraka layers — how the sentence was built")
    layers_out = gr.HTML()
    show = gr.Checkbox(label="Show steps (rules applied and the parallel training sentences)", value=False)
    with gr.Group(visible=False) as steps_box:
        steps_out = gr.HTML()
    gr.Markdown(try_this([
        "Translate <i>Ravi reads a book in the library</i> into Telugu, then change Ravi to Priya. Which rule changed the verb, and how?",
        "Translate <i>the students go to Hyderabad tomorrow</i> into Telugu and Hindi. Find the ZWNJ rule (R7) and the motion rule (R9).",
        "Type a sentence with a word that is not in the dictionary. Where does it appear in each layer? Add it to <code>studio/assets/dict_en_te.json</code>.",
        "Compare BLEU for the rule output and the neural output on the same sentence. Is the higher BLEU always the better translation?"]))

    def run(s, d, r):
        res = translate(s, d)
        src_l, tgt_l = langs(d)
        bl = bleu(res["output"], r) if r.strip() else None
        head = f"<div class='big' style='font-size:26px'>{esc(res['output'])}</div>"
        if bl is not None:
            head += note(f"BLEU against the reference: <b>{bl:.2f}</b>", "ok" if bl > 0.5 else "warn")
        if res["warning"]:
            head += note(esc(res["warning"]), "warn")
        if res["unknown"]:
            head += note("Not in the dictionary: " + esc(", ".join(res["unknown"])), "warn")
        head += "<p><b>Rules applied:</b></p><ul>" + "".join(f"<li><b>{k}</b> {esc(RULES[k])}</li>" for k in res["rules"]) + "</ul>"
        x_lang = tgt_l if src_l == "en" else src_l
        x_sent, en_sent = (res["output"], s) if src_l == "en" else (s, res["output"])
        fs, es, m = alignment(x_sent, en_sent, x_lang)
        if any(v for row in m for v in row):
            al = heatmap_html(fs, es, m, f"P(English word | {LANG_NAME[x_lang]} word) after 15 EM iterations") + note(
                "Dark cells = word pairs that occurred together in the 20 parallel training sentences. Rows of zeros are words "
                "the model never saw — statistical MT needs much more data.", "info")
        else:
            al = note("None of these words occur in the 20-sentence parallel corpus, so IBM Model 1 has nothing to align. "
                      "Try a university question such as <i>where is the library</i>.", "warn")
        if src_l == "en":
            l1 = "<div class='layer'><b>Layer 1 — word by word (English order):</b> " + " · ".join(
                f"{esc(w)}→<b>{esc(g)}</b>" for w, g in res["layer1"]) + "</div>"
        else:
            l1 = "<div class='layer'><b>Layer 1 — word by word:</b> " + " · ".join(
                f"{esc(w)} [{esc(m_)}] → <b>{esc(g)}</b>" if m_ else f"{esc(w)} → <b>{esc(g)}</b>" for w, m_, g in res["layer1"]) + "</div>"
        layers = l1 + f"<div class='layer'><b>Layer 2 — reordered, endings still separate:</b> {esc(res['layer2'])}</div>" + \
            f"<div class='layer'><b>Layer 3 — fluent output:</b> <span class='big'>{esc(res['output'])}</span></div>"
        steps = table_html(["rule", "what it does"], [[k, RULES[k]] for k in res["rules"]]) + \
            "<details><summary>Parallel training sentences for IBM Model 1</summary>" + \
            table_html([LANG_NAME[x_lang], "English"], [list(p) for p in PARALLEL[x_lang]]) + "</details>"
        return head, al, layers, steps

    def run_neural(s, d, r):
        src_l, tgt_l = langs(d)
        out = neural_translate(s, src_l, tgt_l)
        if out is None:
            return note(f"The neural model could not be loaded here ({esc(_NMT['error'])}). In Colab run "
                        "<code>!pip install transformers sentencepiece</code> and click again.", "warn")
        b = f"<br>BLEU against the reference: <b>{bleu(out, r):.2f}</b>" if r.strip() else ""
        return f"<div class='big' style='font-size:26px'>{esc(out)}</div>" + note(
            "NLLB-200 (Meta AI) translates between 200 languages; it was trained on billions of sentence pairs." + b, "info")

    tbtn.click(run, [src, direction, ref], [rule_out, align_out, layers_out, steps_out])
    src.submit(run, [src, direction, ref], [rule_out, align_out, layers_out, steps_out])
    nbtn.click(run_neural, [src, direction, ref], neural_out)
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run, [src, direction, ref], [rule_out, align_out, layers_out, steps_out])}
