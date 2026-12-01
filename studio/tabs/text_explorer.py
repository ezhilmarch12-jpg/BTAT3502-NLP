"""Tab 1 — Text Explorer (Unit I, Weeks 1–3): tokens → POS tags → lemmas → named entities, level by level."""
import re

import nltk
from nltk.stem import WordNetLemmatizer

from bhashasetu.pipeline.analyze import ner, pos_tag as bs_pos_tag, split_sentences
from bhashasetu.pipeline.morph import analyse_te
from bhashasetu.pipeline.normalize import tokenize
from bhashasetu.pipeline.report import _CHUNKER, speech_act
from studio.common import chips, clean_text, concept_box, esc, note, script_of, table_html, try_this

SAMPLES = [
    "Dr. Priya Sharma teaches NLP at The Apollo University in Chittoor. She explains parsing with clear examples. "
    "Can you share her lecture notes?",
    "Ravi submitted two scholarship forms at the office on Monday. They were checked quickly.",
    "విద్యార్థులు లైబ్రరీలో పుస్తకాలు చదువుతారు. పరీక్ష ఫలితాలు ఎప్పుడు వస్తాయి?",
]

# Penn Treebank tag -> simple word class shown on the chip
_CLASS = [("NNP", "NOUN"), ("NN", "NOUN"), ("VB", "VERB"), ("MD", "VERB"), ("JJ", "ADJ"), ("RB", "ADV"), ("WRB", "ADV"),
          ("PRP", "PRON"), ("WP", "PRON"), ("DT", "DET"), ("WDT", "DET"), ("IN", "ADP"), ("TO", "ADP"), ("CD", "NUM"),
          ("CC", "CONJ"), ("RP", "PRT")]
_TE_CLASS = {"NN": "NOUN", "NNP": "NOUN", "NNC": "NOUN", "PRP": "PRON", "VM": "VERB", "VAUX": "VERB", "JJ": "ADJ",
             "RB": "ADV", "QW": "PRON", "PSP": "ADP", "CC": "CONJ", "QC": "NUM", "SYM": "."}
_WN = {"N": "n", "V": "v", "J": "a", "R": "r"}


def word_class(tag: str, lang: str = "en") -> str:
    if lang == "te":
        return _TE_CLASS.get(tag, "X")
    if not tag[0].isalpha():
        return "."
    return next((c for p, c in _CLASS if tag.startswith(p)), "X")


def analyze(text: str) -> dict:
    """Run every level of analysis on the text and return the intermediate results."""
    text = clean_text(text)
    lang = script_of(text)
    sents = split_sentences(text)
    out = {"lang": lang, "sentences": sents, "tokens": [], "tags": [], "lemmas": [], "chunks": [], "entities": [],
           "speech_acts": [(s, speech_act(s)) for s in sents], "coref": []}
    if lang == "te":
        out["tokens"] = tokenize(text)
        out["tags"] = bs_pos_tag(text)
        for w, _ in out["tags"]:
            stem, sufs = analyse_te(w) if re.search("[అ-హ]", w) else (w, [])
            out["lemmas"].append((w, stem, "+".join(sufs) or "—"))
        return out
    lem = WordNetLemmatizer()
    for s in sents:
        toks = nltk.word_tokenize(s)                    # keep capitals: the tagger and NER need them
        tags = nltk.pos_tag(toks)
        out["tokens"] += toks
        out["tags"] += tags
        for w, t in tags:
            lemma = lem.lemmatize(w.lower(), _WN.get(t[0], "n")) if w.isalpha() else w
            suffix = w.lower()[len(lemma):] if w.lower().startswith(lemma) and len(w) > len(lemma) else "—"
            out["lemmas"].append((w, lemma, suffix))
        tree = _CHUNKER.parse(tags)
        out["chunks"] += [(" ".join(w for w, _ in st.leaves()), st.label()) for st in tree if hasattr(st, "label")]
        out["entities"] += ner(s)
    # discourse: link each pronoun to a likely earlier mention (simple recency rules, not full coreference):
    #   he/she/his/her/him -> the most recent person name; they/them/their -> the most recent plural noun; it/its -> singular noun
    person, plural, thing = None, None, None
    people = {e.split()[0] for e, t in out["entities"] if t == "PERSON"}
    tags = out["tags"]
    for i, (w, t) in enumerate(tags):
        lw = w.lower()
        if t == "NNP" and lw not in {"dr.", "dr", "nlp", "the"}:
            run = [w]
            j = i + 1
            while j < len(tags) and tags[j][1] == "NNP":
                run.append(tags[j][0]); j += 1
            titles = {"dr.", "dr", "mr.", "ms.", "mrs.", "prof."}
            starts_run = i == 0 or tags[i - 1][1] != "NNP" or tags[i - 1][0].lower() in titles
            if starts_run and (w in people or i == 0 or tags[i - 1][0] == "." or tags[i - 1][0].lower() in titles):
                person = " ".join(run)
        elif t == "NNS":
            plural = w
        elif t == "NN":
            thing = w
        if lw in {"he", "she", "his", "her", "him"}:
            out["coref"].append((w, person or "?"))
        elif lw in {"they", "them", "their"}:
            out["coref"].append((w, plural or person or "?"))
        elif lw in {"it", "its"}:
            out["coref"].append((w, thing or "?"))
    return out


def render(r: dict) -> tuple[str, str, str]:
    """HTML for the chips, the levels-of-analysis panel and the step tables."""
    lang = r["lang"]
    chip_html = "<h4>Word classes (part-of-speech tags)</h4>" + chips([(w, word_class(t, lang)) for w, t in r["tags"]])
    if r["entities"]:
        chip_html += "<h4>Named entities</h4>" + chips(r["entities"])
    elif lang == "en":
        chip_html += note("No named entities found by the NLTK chunker.", "warn")

    lv = []
    morph = ", ".join(f"{w} → {l}" + (f" + {s}" if s != "—" else "") for w, l, s in r["lemmas"] if s != "—") or "no inflected words"
    lv.append(("1 · Morphology", "How words are built from a stem plus endings.", morph))
    if lang == "en":
        lv.append(("2 · Syntax", "How words group into phrases.", " ".join(f"[{lab} {t}]" for t, lab in r["chunks"]) or "—"))
        lv.append(("3 · Semantics", "What the words refer to (entities).", "; ".join(f"{e} = {t}" for e, t in r["entities"]) or "—"))
    else:
        lv.append(("2 · Syntax", "How words group into phrases.", " · ".join(f"{w}/{t}" for w, t in r["tags"])))
        lv.append(("3 · Semantics", "What the words refer to.", "Telugu NER is not part of BhashaSetu yet (see Try this)."))
    lv.append(("4 · Pragmatics", "What the speaker wants to do with each sentence.",
               " | ".join(f"“{s}” → <b>{a}</b>" for s, a in r["speech_acts"])))
    disc = "; ".join(f"“{p}” → {a}" for p, a in r["coref"]) if r["coref"] else "no pronouns to resolve"
    lv.append(("5 · Discourse", "How sentences connect (pronoun → the name it refers to).",
               f"{len(r['sentences'])} sentence(s). {esc(disc)}"))
    levels = "".join(f'<div class="level"><div><div class="level-name">{n}</div><div style="font-size:13px">{d}</div></div>'
                     f"<div>{v if n.startswith('4') else esc(v)}</div></div>" for n, d, v in lv)

    steps = "<h4>Step 1 — sentences</h4>" + table_html(["#", "sentence"], [[i + 1, s] for i, s in enumerate(r["sentences"])])
    steps += "<h4>Step 2 — tokens and tags</h4>" + table_html(
        ["token", "tag", "word class", "lemma / stem", "ending"],
        [[w, t, word_class(t, lang), l, s] for (w, t), (_, l, s) in zip(r["tags"], r["lemmas"])])
    if lang == "te":
        steps += note("The Telugu tagger is trained on NLTK's small <i>indian/telugu.pos</i> corpus; words it never saw get the "
                      "default tag NN. Running the stem through the morphological analyser first is one way to improve this.", "warn")
    return chip_html, levels, steps


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Text Explorer — levels of language analysis", "Unit I", "Weeks 1–3",
                        "A computer reads text in layers. <b>Morphology</b> looks inside words, <b>syntax</b> groups words into "
                        "phrases, <b>semantics</b> finds what they refer to, <b>pragmatics</b> asks what the speaker wants, and "
                        "<b>discourse</b> links sentences together. Type any English or Telugu text and watch each layer appear."))
    with gr.Row():
        with gr.Column(scale=3):
            inp = gr.Textbox(label="Text (English or Telugu)", lines=4, value=SAMPLES[0])
            gr.Examples([[s] for s in SAMPLES], inputs=inp, label="Sample texts — click one")
        with gr.Column(scale=1):
            btn = gr.Button("Analyse ▶", variant="primary", size="lg")
            show = gr.Checkbox(label="Show steps", value=False)
    chip_out = gr.HTML()
    gr.Markdown("### Levels of analysis")
    lv_out = gr.HTML()
    with gr.Group(visible=False) as steps_box:
        steps_out = gr.HTML()
    gr.Markdown(try_this([
        "In the second sample, change <i>at the office</i> to <i>to the accounts office</i>. What does <i>They</i> link to now, and why? (Hint: look at the tag of <i>accounts</i>.)",
        "Change <i>Can you share her lecture notes?</i> to <i>Please send her lecture notes.</i> — which level changes, and to what? Then try <i>Share her lecture notes.</i> and explain the result.",
        "The named-entity chunker missed <i>Priya Sharma</i> in the first sample. Remove <i>Dr.</i> and analyse again — what changes, and why?",
        "Open the Telugu sample with <b>Show steps</b>. How many words got the default tag NN?"]))

    def run(t):
        return render(analyze(t))

    btn.click(run, inp, [chip_out, lv_out, steps_out])
    inp.submit(run, inp, [chip_out, lv_out, steps_out])
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run, inp, [chip_out, lv_out, steps_out])}
