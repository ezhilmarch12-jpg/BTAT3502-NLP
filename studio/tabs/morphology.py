"""Tab 3 — Morphology & Features (Unit II, Weeks 5–6): word → stem + affixes, feature structures,
unification and subject–verb agreement."""
import re

import nltk
from nltk.corpus import wordnet as wn
from nltk.featstruct import FeatStruct

from bhashasetu.parser.features import check_agreement
from bhashasetu.pipeline.morph import MEANING as TE_MEANING, analyse_te
from studio.common import concept_box, esc, note, script_of, table_html, try_this

PREFIXES = {"un": "not", "re": "again", "dis": "opposite of", "pre": "before", "mis": "wrongly", "over": "too much",
            "non": "not", "inter": "between"}
SUFFIXES = [  # (suffix, meaning, feature it adds) — longest first is enforced below
    ("ations", "noun: act of (plural)", {"NUM": "pl"}), ("ation", "noun: act of", {}), ("ments", "noun: result (plural)", {"NUM": "pl"}),
    ("ment", "noun: result of", {}), ("ness", "noun: quality of", {}), ("ities", "noun: quality (plural)", {"NUM": "pl"}),
    ("ity", "noun: quality of", {}), ("able", "adjective: can be", {}), ("ful", "adjective: full of", {}),
    ("less", "adjective: without", {}), ("ers", "noun: one who (plural)", {"NUM": "pl"}), ("er", "one who / more", {}),
    ("est", "adjective: most", {"DEGREE": "superl"}), ("ing", "verb: ongoing action", {"FORM": "prog"}),
    ("ed", "verb: past", {"TENSE": "past"}), ("ly", "adverb: in a … way", {}), ("ies", "plural / 3rd person", {"NUM": "pl"}),
    ("es", "plural / 3rd person", {"NUM": "pl"}), ("s", "plural / 3rd person", {"NUM": "pl"}),
]
SUFFIXES.sort(key=lambda x: -len(x[0]))
PRONOUN_FEATS = {"i": "[PER=1, NUM=sg]", "we": "[PER=1, NUM=pl]", "you": "[PER=2]", "he": "[PER=3, NUM=sg, GEND=m]",
                 "she": "[PER=3, NUM=sg, GEND=f]", "it": "[PER=3, NUM=sg, GEND=n]", "they": "[PER=3, NUM=pl]"}
TE_VERB_ENDINGS = [  # (ending, features) for common Telugu verb forms
    ("తారు", "[PER=3, NUM=pl, TENSE=fut_hab]"), ("తాడు", "[PER=3, NUM=sg, GEND=m, TENSE=fut_hab]"),
    ("తుంది", "[PER=3, NUM=sg, GEND=nm, TENSE=fut_hab]"), ("తాను", "[PER=1, NUM=sg, TENSE=fut_hab]"),
    ("తాము", "[PER=1, NUM=pl, TENSE=fut_hab]"), ("ాడు", "[PER=3, NUM=sg, GEND=m, TENSE=past]"),
    ("ారు", "[PER=3, NUM=pl, TENSE=past]"), ("ింది", "[PER=3, NUM=sg, GEND=nm, TENSE=past]"), ("ాను", "[PER=1, NUM=sg, TENSE=past]"),
]
TE_CASE = {"PL": ("NUM", "pl"), "PL.OBL": ("NUM", "pl"), "LOC": ("CASE", "loc"), "LOC.GEN": ("CASE", "loc"), "DAT": ("CASE", "dat"),
           "ACC": ("CASE", "acc"), "INS": ("CASE", "ins"), "ABL": ("CASE", "abl"), "ON": ("CASE", "on"),
           "PL.DAT": ("CASE", "dat"), "PL.ACC": ("CASE", "acc"), "PL.INS": ("CASE", "ins"), "PL.LOC": ("CASE", "loc")}
SAMPLE_WORDS = ["unhappiness", "reopened", "students", "studies", "running", "carefully", "విద్యార్థులకు", "లైబ్రరీలో", "చదువుతారు"]
UNIFY_SAMPLES = [
    ["[NUM=sg, PER=3]", "[NUM=sg, TENSE=pres]"],
    ["[NUM=sg, PER=3]", "[NUM=pl]"],
    ["[AGR=[NUM=pl, PER=3]]", "[AGR=[PER=3], CAT=NP]"],
]
AGREEMENT_SAMPLES = ["the exams are ready", "the exam are ready", "these results are out", "the forms is due"]


def _is_word(w: str) -> bool:
    return len(w) >= 2 and bool(wn.synsets(w))


def _stem_candidates(base: str, suf: str = ""):
    """Spelling repairs: y-restored (studi→study), base, base+'e' (mak→make), undoubled (runn→run)."""
    if base.endswith("i"):
        yield base[:-1] + "y"
    if suf == "ies":
        yield base + "y"
        return
    yield base
    yield base + "e"
    if len(base) > 2 and base[-1] == base[-2]:
        yield base[:-1]


def analyse_en(word: str) -> dict:
    """Strip suffixes (right to left) and prefixes, checking each stem against WordNet. Returns the steps."""
    w = word.lower()
    steps, feats, morphs = [], {}, []
    changed = True
    while changed:
        changed = False
        for suf, meaning, f in SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 2:
                valid = [c for c in _stem_candidates(w[: -len(suf)], suf) if _is_word(c)]
                for cand in sorted(valid, key=lambda c: -len(wn.synsets(c)))[:1]:   # the commonest real word wins
                        steps.append((w, f"-{suf}", meaning, cand))
                        morphs.insert(0, f"-{suf}")
                        feats.update(f)
                        w, changed = cand, True
                        break
            if changed:
                break
    for pre, meaning in PREFIXES.items():
        if w.startswith(pre) and _is_word(w[len(pre):]) and len(w) - len(pre) >= 3:
            steps.append((w, f"{pre}-", meaning, w[len(pre):]))
            morphs.insert(0, f"{pre}-")
            w = w[len(pre):]
            break
    if word.lower() in PRONOUN_FEATS:
        feats = dict(FeatStruct(PRONOUN_FEATS[word.lower()]))
    if morphs and morphs[-1] in ("-s", "-es", "-ies") and wn.synsets(w, pos="v"):
        feats = {"NUM": f"pl (as a noun: 'the {word.lower()}')", "PER·NUM·TENSE": f"3·sg·pres (as a verb: 'she {word.lower()}')"}
    return {"word": word, "stem": w, "morphs": morphs, "steps": steps, "features": feats}


def analyse_word(word: str) -> dict:
    word = word.strip()
    if script_of(word) != "te":
        return analyse_en(word)
    for end, fs in TE_VERB_ENDINGS:
        if word.endswith(end) and len(word) > len(end) + 1:
            return {"word": word, "stem": word[: -len(end)], "morphs": [f"-{end}"],
                    "steps": [(word, f"-{end}", "verb ending (person, number, tense)", word[: -len(end)])],
                    "features": dict(FeatStruct(fs))}
    stem, glosses = analyse_te(word)
    feats, steps, cur = {}, [], word
    rev = {v: k for k, v in TE_MEANING.items()}
    for g in reversed(glosses):
        suf = next((s for s, m in TE_MEANING.items() if m == g and cur.endswith(s)), rev.get(g, ""))
        nxt = cur[: -len(suf)] if suf and cur.endswith(suf) else cur
        steps.append((cur, f"-{suf}", g, nxt))
        cur = nxt
        k, v = TE_CASE.get(g, ("", ""))
        if k:
            feats.setdefault(k, v)
        if g.startswith("PL"):
            feats["NUM"] = "pl"
    feats.setdefault("NUM", "sg")
    return {"word": word, "stem": stem, "morphs": [m for _, m, _, _ in reversed(steps)], "steps": steps, "features": feats}


def feat_html(feats: dict) -> str:
    """Draw a feature structure as an attribute–value matrix."""
    if not feats:
        return '<span style="color:#64748b">[ ] (no features found)</span>'
    rows = "".join(f"<tr><td style='font-weight:700;color:#0e7490;padding-right:14px'>{esc(k)}</td><td>{esc(v)}</td></tr>"
                   for k, v in feats.items())
    return ("<div style='display:inline-flex;align-items:stretch;font-size:18px'><div style='border:2px solid #334155;border-right:none;width:8px'></div>"
            f"<table style='margin:6px 10px'>{rows}</table><div style='border:2px solid #334155;border-left:none;width:8px'></div></div>")


def unify(a: str, b: str) -> dict:
    """Unify two feature structures written in NLTK notation; report the clash if it fails."""
    fa, fb = FeatStruct(a), FeatStruct(b)
    result = fa.unify(fb)
    clash = []
    if result is None:
        def walk(x, y, path=""):
            for k in set(x) & set(y):
                if isinstance(x[k], FeatStruct) and isinstance(y[k], FeatStruct):
                    walk(x[k], y[k], f"{path}{k}.")
                elif x[k] != y[k]:
                    clash.append(f"{path}{k}: {x[k]} ≠ {y[k]}")
        walk(fa, fb)
    return {"a": fa, "b": fb, "result": result, "clash": clash}


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Morphology & Features — what is inside a word", "Unit II", "Weeks 5–6",
                        "<b>Morphology</b> splits a word into a <b>stem</b> and <b>affixes</b> (<i>un+happy+ness</i>, "
                        "<i>విద్యార్థి+లకు</i>). Each affix adds a <b>feature</b> such as number, person, tense or case. A "
                        "<b>feature structure</b> collects them, and <b>unification</b> merges two structures — or fails when "
                        "they disagree. Grammars use this to reject <i>the exam are ready</i>."))
    with gr.Row():
        with gr.Column():
            word = gr.Textbox(label="Word (English or Telugu)", value="unhappiness")
            gr.Examples([[w] for w in SAMPLE_WORDS], inputs=word, label="Sample words")
            wbtn = gr.Button("Analyse word ▶", variant="primary")
            seg = gr.HTML()
            show = gr.Checkbox(label="Show steps", value=True)
            with gr.Group() as steps_box:
                steps_out = gr.HTML()
        with gr.Column():
            gr.Markdown("### Unification")
            fa = gr.Textbox(label="Feature structure A", value=UNIFY_SAMPLES[0][0])
            fb = gr.Textbox(label="Feature structure B", value=UNIFY_SAMPLES[0][1])
            gr.Examples(UNIFY_SAMPLES, inputs=[fa, fb], label="Sample pairs")
            ubtn = gr.Button("Unify A ⊔ B ▶", variant="primary")
            uni = gr.HTML()
            gr.Markdown("### Agreement checker (BhashaSetu feature grammar)")
            sent = gr.Textbox(label="Sentence", value="the exam are ready")
            gr.Examples([[s] for s in AGREEMENT_SAMPLES], inputs=sent, label="Sample sentences")
            abtn = gr.Button("Check agreement ▶")
            agr = gr.HTML()
    gr.Markdown(try_this([
        "Analyse <i>studies</i> and <i>studying</i>. Which spelling repair rule brings back the stem <i>study</i>?",
        "Find an English word the analyser splits wrongly (try <i>business</i> or <i>reader</i>). Why does checking the stem in a dictionary not always help?",
        "Unify <code>[AGR=[NUM=sg]]</code> with <code>[AGR=[NUM=?n], SUBJ=[NUM=?n]]</code>. What value does SUBJ get, and why?",
        "Analyse <i>విద్యార్థులకు</i>. The stem comes out as <i>విద్యార్థు</i>, not <i>విద్యార్థి</i>. Which Telugu spelling change (sandhi) does the analyser not undo?"]))

    def run_word(w):
        r = analyse_word(w)
        parts = " + ".join([f"<b>{esc(r['stem'])}</b>"] + [esc(m) for m in r["morphs"]])
        pre = [m for m in r["morphs"] if m.endswith("-") and not m.startswith("-")]
        if pre:
            parts = " + ".join([esc(m) for m in pre] + [f"<b>{esc(r['stem'])}</b>"] + [esc(m) for m in r["morphs"] if m not in pre])
        top = f"<div class='big'>{esc(r['word'])} = {parts}</div><p>Features:</p>" + feat_html(r["features"])
        steps = table_html(["word so far", "affix removed", "meaning", "what is left"], [list(s) for s in r["steps"]]) if r["steps"] \
            else note("No affix found: the word is already a stem (or not in the rules).")
        return top, steps

    def run_unify(a, b):
        try:
            r = unify(a, b)
        except ValueError as e:
            return note(f"Could not read the feature structure: {esc(e)}. Use the form <code>[NUM=sg, PER=3]</code>.", "bad")
        head = f"<p>A = {feat_html(dict(r['a']))} &nbsp; ⊔ &nbsp; B = {feat_html(dict(r['b']))}</p>"
        if r["result"] is None:
            return head + note("❌ <b>Unification fails</b> — " + esc("; ".join(r["clash"])), "bad")
        return head + note("✅ <b>Unification succeeds.</b> The result has every feature of A and B:", "ok") + \
            f"<pre style='font-size:16px'>{esc(r['result'])}</pre>"

    def run_agree(s):
        v = check_agreement(s)
        kind = {"ok": "ok", "agreement error": "bad"}.get(v, "warn")
        msg = {"ok": "✅ Grammatical: subject and verb agree in number.",
               "agreement error": "❌ Agreement error: the subject and the verb disagree in NUM (singular vs plural).",
               "not covered": "⚠️ Not covered: a word or structure is outside the small feature grammar."}[v]
        return note(msg, kind)

    wbtn.click(run_word, word, [seg, steps_out])
    word.submit(run_word, word, [seg, steps_out])
    ubtn.click(run_unify, [fa, fb], uni)
    abtn.click(run_agree, sent, agr)
    sent.submit(run_agree, sent, agr)
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run_word, word, [seg, steps_out])}
