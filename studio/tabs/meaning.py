"""Tab 5 — Meaning Builder (Unit IV, Weeks 9–10): sentence → thematic roles → logical form, question logical forms
answered from a knowledge base, and word sense disambiguation with the Lesk algorithm."""
import nltk
from nltk.corpus import stopwords, wordnet as wn
from nltk.stem import WordNetLemmatizer

from bhashasetu.semantics.kb import FACTS, answer as kb_answer
from studio.common import chips, concept_box, esc, note, table_html, try_this

ROLE_SAMPLES = [
    "Ravi wrote the exam in the hall with a blue pen.",
    "The form was submitted by Priya on Monday.",
    "The professor gave the students the results.",
    "Priya sent the scholarship form to the accounts office.",
]
QUESTION_SAMPLES = ["When is the semester exam?", "Where is the library?", "How much is the hostel fee?", "పరీక్ష ఎప్పుడు?"]
WSD_SAMPLES = [
    ["I deposited the cheque at the bank before it closed.", "bank"],
    ["The farmer drank water from the river bank.", "bank"],
    ["The student wrote the answer on a sheet of paper.", "paper"],
    ["She presented her research paper at the conference.", "paper"],
]
PREP_ROLE = {"with": "INSTRUMENT", "in": "LOCATION", "at": "LOCATION", "on": "LOCATION", "to": "GOAL", "into": "GOAL",
             "from": "SOURCE", "for": "BENEFICIARY", "by": "AGENT"}
TIME_WORDS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "morning", "evening",
              "today", "tomorrow", "yesterday", "night", "week", "semester"}
ROLE_COLOURS = {"AGENT": "#fde68a", "THEME": "#bfdbfe", "RECIPIENT": "#ddd6fe", "INSTRUMENT": "#bbf7d0", "LOCATION": "#a7f3d0",
                "GOAL": "#fecaca", "SOURCE": "#fed7aa", "TIME": "#e9d5ff", "BENEFICIARY": "#fbcfe8", "VERB": "#e5e7eb"}
BE = {"is", "are", "was", "were", "been", "be", "being"}
_LEM = WordNetLemmatizer()
_STOP = set(stopwords.words("english"))


def _np_chunks(tags):
    """Group tokens into NPs: (det/possessive) adjectives* nouns+, or a pronoun / name."""
    grammar = "NP: {<DT|PRP\\$|CD>?<JJ.*>*<NN.*>+}\n    {<PRP>}"
    tree = nltk.RegexpParser(grammar).parse(tags)
    items = []
    for st in tree:
        if hasattr(st, "label"):
            items.append(("NP", " ".join(w for w, _ in st.leaves()), st.leaves()))
        else:
            items.append((st[1], st[0], [st]))
    return items


def _head(np_words):
    return [w for w, t in np_words if t.startswith("NN") or t == "PRP"][-1].lower()


def thematic_roles(sentence: str) -> dict:
    """Assign thematic roles with simple, explainable rules (active and passive voice)."""
    tags = nltk.pos_tag(nltk.word_tokenize(sentence))
    items = _np_chunks(tags)
    rules, roles = [], []
    verb_i = next((i for i, (k, w, _) in enumerate(items) if k.startswith("VB") and w.lower() not in BE and k != "VBG" or
                   (k == "VBN")), None)
    if verb_i is None:
        return {"roles": [], "verb": None, "passive": False, "rules": ["No main verb found."], "lf": None, "tags": tags}
    verb_word = items[verb_i][1]
    passive = items[verb_i][0] == "VBN" and any(w.lower() in BE for k, w, _ in items[:verb_i])
    lemma = _LEM.lemmatize(verb_word.lower(), "v")
    vtag = items[verb_i][0]
    if passive:
        tense = "present" if any(w.lower() in {"is", "are"} for _, w, _ in items[:verb_i]) else "past"
    else:
        tense = "past" if vtag == "VBD" or (vtag == "VBP" and verb_word.lower() != lemma) else "present"
    before = [x for x in items[:verb_i] if x[0] == "NP"]
    if before:
        subj = before[-1]
        r = "THEME" if passive else "AGENT"
        roles.append((subj[1], r, _head(subj[2])))
        rules.append(f"R1: the subject “{subj[1]}” comes before the verb → {r}" + (" (passive voice: the subject is what is acted on)" if passive else ""))
    prep, objects = None, []
    for k, w, leaves in items[verb_i + 1:]:
        if k == "IN" or k == "TO":
            prep = w.lower()
        elif k == "NP":
            if prep:
                r = "TIME" if _head(leaves) in TIME_WORDS else PREP_ROLE.get(prep, "OBLIQUE")
                roles.append((w, r, _head(leaves)))
                rules.append(f"R3: “{prep} {w}” — the preposition “{prep}” marks {r}")
                prep = None
            else:
                objects.append((w, leaves))
    if len(objects) == 2:
        roles.append((objects[0][0], "RECIPIENT", _head(objects[0][1])))
        roles.append((objects[1][0], "THEME", _head(objects[1][1])))
        rules.append(f"R2: two objects after the verb → the first (“{objects[0][0]}”) is RECIPIENT, the second THEME")
    elif objects:
        roles.append((objects[0][0], "THEME", _head(objects[0][1])))
        rules.append(f"R2: the direct object “{objects[0][0]}” → THEME")
    order = ["AGENT", "THEME", "RECIPIENT", "INSTRUMENT", "LOCATION", "GOAL", "SOURCE", "BENEFICIARY", "TIME"]
    roles.sort(key=lambda x: order.index(x[1]) if x[1] in order else 99)
    lf_parts = [f"{lemma}(e)"] + [f"{r.lower()}(e, {h})" for _, r, h in roles] + [f"{tense}(e)"]
    return {"roles": roles, "verb": verb_word, "lemma": lemma, "passive": passive, "rules": rules,
            "lf": "∃e. " + " ∧ ".join(lf_parts), "tags": tags}


def _bag(text):
    return {_LEM.lemmatize(w.lower()) for w in nltk.word_tokenize(text) if w.isalpha() and w.lower() not in _STOP}


def signature(sense, extended: bool = False) -> set:
    """Words describing a sense: its gloss and examples; extended Lesk adds the glosses and names of related senses."""
    text = sense.definition() + " " + " ".join(sense.examples())
    if extended:
        text += " " + " ".join(l.name().replace("_", " ") for l in sense.lemmas())
        for r in sense.hypernyms() + sense.hyponyms() + sense.part_meronyms() + sense.member_holonyms():
            text += " " + r.definition() + " " + " ".join(l.name().replace("_", " ") for l in r.lemmas())
    return _bag(text)


def lesk(sentence: str, word: str, extended: bool = False) -> dict:
    """Lesk: the sense whose signature shares the most words with the sentence (ties → the first, most frequent sense)."""
    ctx = _bag(sentence)
    ctx.discard(word.lower())
    rows = []
    for s in wn.synsets(word):
        overlap = sorted(ctx & signature(s, extended))
        rows.append({"sense": s.name(), "pos": s.pos(), "gloss": s.definition(), "overlap": overlap, "score": len(overlap)})
    best = max(range(len(rows)), key=lambda i: rows[i]["score"]) if rows else None   # ties → the first (most frequent) sense
    return {"context": sorted(ctx), "senses": rows, "best": best}


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Meaning Builder — semantic interpretation and word senses", "Unit IV", "Weeks 9–10",
                        "<b>Semantic interpretation</b> turns a parsed sentence into meaning. <b>Thematic roles</b> say who did what to "
                        "whom: AGENT (the doer), THEME (the thing acted on), RECIPIENT, INSTRUMENT, LOCATION, TIME. These become a "
                        "<b>logical form</b> — a formula a program can reason with. Words with many meanings need <b>word sense "
                        "disambiguation</b>; the <b>Lesk</b> algorithm picks the dictionary sense whose definition shares most words "
                        "with the sentence — a simple idea that is often wrong, as you will see."))
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1 · Thematic roles → logical form")
            s = gr.Textbox(label="Sentence", value=ROLE_SAMPLES[0])
            gr.Examples([[x] for x in ROLE_SAMPLES], inputs=s, label="Samples")
            rbtn = gr.Button("Build meaning ▶", variant="primary")
            rout = gr.HTML()
            show = gr.Checkbox(label="Show steps (rules applied and POS tags)", value=False)
            with gr.Group(visible=False) as steps_box:
                rsteps = gr.HTML()
        with gr.Column():
            gr.Markdown("### 2 · Questions as logical forms (BhashaSetu)")
            q = gr.Textbox(label="Question (English or Telugu)", value=QUESTION_SAMPLES[0])
            gr.Examples([[x] for x in QUESTION_SAMPLES], inputs=q, label="Samples")
            qbtn = gr.Button("Translate to logical form ▶", variant="primary")
            qout = gr.HTML()
    gr.Markdown("### 3 · Word sense disambiguation (Lesk)")
    with gr.Row():
        ws = gr.Textbox(label="Sentence", value=WSD_SAMPLES[0][0], scale=3)
        ww = gr.Textbox(label="Ambiguous word", value="bank", scale=1)
    gr.Examples(WSD_SAMPLES, inputs=[ws, ww], label="Samples")
    wm = gr.Radio(["Simple Lesk", "Extended Lesk"], value="Simple Lesk", label="Method",
                  info="Extended Lesk also compares the definitions of related senses (broader and narrower meanings).")
    wbtn = gr.Button("Disambiguate ▶", variant="primary")
    wout = gr.HTML()
    gr.Markdown(try_this([
        "Rewrite <i>Ravi wrote the exam</i> in the passive voice. Do AGENT and THEME stay with the same people and things?",
        "Try <i>Ravi ate the rice with a spoon</i> and then <i>Ravi ate the rice with Priya</i>. What role does the rule give Priya? What should it be?",
        "Run the first <i>bank</i> sample with Simple Lesk, then Extended Lesk. Which shared word rescued the extended version? Now try both <i>paper</i> samples — why does Lesk still fail?",
        "Ask BhashaSetu <i>Where are the results?</i>. Which part of the logical form changed from <i>When is the exam?</i>"]))

    def run_roles(t):
        r = thematic_roles(t)
        if not r["roles"]:
            return note("Could not find a main verb and its phrases.", "bad"), ""
        items = [(r["verb"], "VERB")] + [(p, role) for p, role, _ in r["roles"]]
        html = chips(items, ROLE_COLOURS)
        html += f"<p>Voice: <b>{'passive' if r['passive'] else 'active'}</b></p>"
        html += f"<div class='note note-info'><b>Logical form</b><br><span class='big' style='font-family:Consolas,monospace'>{esc(r['lf'])}</span><br>" \
                "<span style='font-size:14px'>Read: there is an event <i>e</i> of the kind <b>" + esc(r["lemma"]) + "</b>, and these are its participants.</span></div>"
        steps = "<ol>" + "".join(f"<li>{esc(x)}</li>" for x in r["rules"]) + "</ol>" + \
                "<p><b>POS tags:</b> " + esc(" ".join(f"{w}/{t}" for w, t in r["tags"])) + "</p>"
        return html, steps

    def run_q(t):
        r = kb_answer(t)
        if r["lf"] is None:
            return note(esc(r["answer"]), "warn")
        return (f"<div class='note note-info'><b>Logical form</b><br><span class='big' style='font-family:Consolas,monospace'>"
                f"{esc(r['lf'])}</span><br><span style='font-size:14px'>Read: “the x such that x is the "
                f"{esc(r['lf'].split('.')[1].split('(')[0])} of {esc(r['lf'].split('(')[1].split(',')[0])}”</span></div>"
                + note(f"<b>Answer from the knowledge base:</b> {esc(r['answer'])}", "ok")
                + "<details><summary>Knowledge base (sample data)</summary>"
                + table_html(["concept", "facts"], [[k, "; ".join(f"{a}: {v}" for a, v in d.items())] for k, d in FACTS.items()])
                + "</details>")

    def run_wsd(t, w, m):
        r = lesk(t, w.strip(), extended=m.startswith("Extended"))
        if not r["senses"]:
            return note(f"WordNet has no senses for “{esc(w)}”.", "bad")
        rows = [[s["sense"], s["pos"], s["gloss"], ", ".join(s["overlap"]) or "—", s["score"]] for s in r["senses"]]
        best = r["senses"][r["best"]]
        tie = sum(1 for s in r["senses"] if s["score"] == best["score"])
        head = note(f"Chosen sense: <b>{esc(best['sense'])}</b> — {esc(best['gloss'])} (overlap {best['score']})"
                    + (f"<br>⚠️ {tie} senses tie with this score, so Lesk falls back to the first (most frequent) sense — this is a guess."
                       if tie > 1 else ""), "ok" if tie == 1 and best["score"] > 0 else "warn")
        return head + f"<p><b>Context words:</b> {esc(', '.join(r['context']))}</p>" + \
            table_html(["sense", "pos", "dictionary gloss", "shared words", "score"], rows, {r["best"]})

    rbtn.click(run_roles, s, [rout, rsteps])
    s.submit(run_roles, s, [rout, rsteps])
    qbtn.click(run_q, q, qout)
    q.submit(run_q, q, qout)
    wbtn.click(run_wsd, [ws, ww, wm], wout)
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run_roles, s, [rout, rsteps])}
