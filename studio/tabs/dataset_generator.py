"""Tab 10 — Dataset Generator (cross-unit, Weeks 11–14): labelled synthetic NLP data from templates and the n-gram model,
for students' mini-projects — sentiment, NER (BIO tags), parallel sentence pairs, question–answer pairs and
LM-generated queries. Preview, label balance and CSV/JSON download."""
import json
import os
import random
import tempfile
from collections import Counter

import pandas as pd

from bhashasetu.lm.corpus import DOMAIN_QUERIES
from bhashasetu.lm.ngram import NgramLM
from bhashasetu.semantics.kb import FACTS
from studio.common import bar_chart, concept_box, esc, note, try_this
from studio.tabs.translator import en_to_x
from studio.tabs.text_generator import generate

TYPES = ["Sentiment sentences", "NER-tagged sentences (BIO)", "Parallel pairs (English–Telugu / Hindi)",
         "Question–answer pairs", "LM-generated queries (n-gram)"]

SUBJECTS_EN = ["the library", "the hostel food", "the exam portal", "the bus service", "the NLP lab", "the canteen",
               "the Wi-Fi", "the sports ground", "the scholarship office", "the online portal"]
PRED = {
    "positive": ["is very helpful", "works smoothly", "was excellent this week", "is clean and quiet", "has improved a lot",
                 "is the best part of the campus"],
    "negative": ["is always crowded", "keeps crashing", "was terrible today", "is too slow", "needs urgent repair",
                 "is the worst part of the campus"],
    "neutral": ["opens at 9 am", "is in Block B", "will be closed on Sunday", "was discussed in the meeting",
                "has a new timetable", "is managed by the office staff"],
}
NEGATED = {"positive": ["is not helpful", "does not work smoothly"], "negative": ["is not crowded", "is not slow"]}
SUBJECTS_TE = ["లైబ్రరీ", "హాస్టల్ భోజనం", "బస్సు సేవ", "క్యాంటీన్", "వై-ఫై", "ల్యాబ్"]
PRED_TE = {"positive": ["చాలా బాగుంది", "చాలా ఉపయోగకరంగా ఉంది", "శుభ్రంగా ఉంది"],
           "negative": ["అస్సలు బాగాలేదు", "చాలా నెమ్మదిగా ఉంది", "ఎప్పుడూ రద్దీగా ఉంటుంది"],
           "neutral": ["ఉదయం 9 గంటలకు తెరుస్తారు", "బ్లాక్ బి లో ఉంది", "ఆదివారం మూసి ఉంటుంది"]}

PER = ["Ravi Kumar", "Priya Sharma", "Anjali Reddy", "Mohammed Irfan", "Lakshmi Devi", "Arjun Naidu", "Sneha Rao", "Kiran"]
ORG = ["The Apollo University", "ISRO", "Infosys", "AI4Bharat", "Tata Consultancy Services", "the NLP Society"]
LOC = ["Chittoor", "Hyderabad", "Tirupati", "Chennai", "Bengaluru", "Vijayawada"]
DATE = ["Monday", "5 January", "Friday", "15 August", "20 December"]
NER_TEMPLATES = ["{PER} joined {ORG} in {LOC} on {DATE} .", "{PER} visited {LOC} with {PER2} .",
                 "{ORG} opened a new office in {LOC} .", "On {DATE} , {PER} gave a talk at {ORG} .",
                 "{PER} moved from {LOC} to {LOC2} ."]

PAR_NAMES = ["Ravi", "Priya", "the student", "the students", "the teacher", "I", "we", "she", "he"]
PAR_VERBS = [("reads", "a book"), ("writes", "a letter"), ("pays", "the fee"), ("reads", "the notes"), ("sends", "the form")]
PAR_PLACES = ["library", "hostel", "office", "college", "hall"]
PAR_TEMPLATES = ["{S} {V} {O} in the {P}", "where is the {P}", "{S} {V} {O}", "{S} {GO} to the {P} tomorrow",
                 "how much is the {N} fee", "when does the bus come"]

QA_TEMPLATES = {
    "TIME": ["When {is} the {c}?", "What is the date of the {c}?", "Tell me when the {c} {is}."],
    "PLACE": ["Where {is} the {c}?", "Where can I find the {c}?", "Which place {is} the {c} in?"],
    "AMOUNT": ["How much is the {c} fee?", "What does the {c} cost?", "Tell me the {c} fee."],
    "METHOD": ["How do I apply for the {c}?", "What is the process for the {c}?"],
}


def _agree(subj: str, verb: str) -> str:
    """'reads' → 'read' after I / we / they / plural subjects."""
    if subj in ("I", "we", "the students", "they"):
        return {"reads": "read", "writes": "write", "pays": "pay", "sends": "send", "goes": "go"}.get(verb, verb)
    return verb


def gen_sentiment(n, rng, lang="en", negation=False):
    rows = []
    labels = list(PRED)
    for i in range(n):
        lab = labels[i % 3]
        if lang == "te":
            s, p = rng.choice(SUBJECTS_TE), rng.choice(PRED_TE[lab])
            rows.append({"text": f"{s} {p}", "label": lab, "template": "{SUBJECT} {PREDICATE}"})
            continue
        s = rng.choice(SUBJECTS_EN)
        if negation and lab in NEGATED and rng.random() < 0.3:
            p, lab2, tpl = rng.choice(NEGATED[lab]), {"positive": "negative", "negative": "positive"}[lab], "{SUBJECT} {NEGATED PREDICATE}"
            rows.append({"text": f"{s[0].upper()}{s[1:]} {p}.", "label": lab2, "template": tpl})
        else:
            rows.append({"text": f"{s[0].upper()}{s[1:]} {rng.choice(PRED[lab])}.", "label": lab, "template": "{SUBJECT} {PREDICATE}"})
    return rows


def gen_ner(n, rng, **_):
    rows = []
    for _ in range(n):
        tpl = rng.choice(NER_TEMPLATES)
        fills = {"PER": rng.choice(PER), "ORG": rng.choice(ORG), "LOC": rng.choice(LOC), "DATE": rng.choice(DATE)}
        fills["PER2"] = rng.choice([p for p in PER if p != fills["PER"]])
        fills["LOC2"] = rng.choice([l for l in LOC if l != fills["LOC"]])
        toks, tags = [], []
        for part in tpl.split():
            if part.startswith("{") and part.endswith("}"):
                key = part[1:-1]
                ent = key.rstrip("2")
                ws = fills[key].split()
                toks += ws
                tags += [f"B-{ent}"] + [f"I-{ent}"] * (len(ws) - 1)
            else:
                toks.append(part)
                tags.append("O")
        rows.append({"text": " ".join(toks).replace(" .", ".").replace(" ,", ","), "tokens": " ".join(toks),
                     "tags": " ".join(tags), "label": "|".join(sorted({t[2:] for t in tags if t != "O"})), "template": tpl})
    return rows


def gen_parallel(n, rng, lang="te", **_):
    rows, seen = [], set()
    for _ in range(n * 5):
        if len(rows) >= n:
            break
        tpl = rng.choice(PAR_TEMPLATES)
        s = rng.choice(PAR_NAMES)
        v, o = rng.choice(PAR_VERBS)
        en = tpl.format(S=s, V=_agree(s, v), GO=_agree(s, "goes"), O=o, P=rng.choice(PAR_PLACES),
                        N=rng.choice(["hostel", "exam", "bus", "semester"]))
        if en in seen:
            continue
        seen.add(en)
        res = en_to_x(en, lang)
        if res["unknown"]:
            continue
        rows.append({"english": en[0].upper() + en[1:], "translation": res["output"], "label": "question" if en.split()[0] in
                     ("where", "how", "when") else "statement", "rules": " ".join(res["rules"]), "template": tpl})
    return rows


def gen_qa(n, rng, **_):
    pool = []
    for concept, facts in FACTS.items():
        for atype, value in facts.items():
            for q in QA_TEMPLATES.get(atype, []):
                c = concept if atype != "AMOUNT" or concept not in ("fee",) else "tuition"
                pool.append({"question": q.format(c=c, **{"is": "are" if c.endswith("s") else "is"}), "answer": value, "label": atype, "concept": concept, "template": q})
    rng.shuffle(pool)
    return pool[:n]                       # every row is distinct; the UI warns when fewer than n can be made


def gen_lm(n, rng, **_):
    lm = NgramLM([q.split() for q in DOMAIN_QUERIES], n=3, method="kn", min_count=1)
    train = set(DOMAIN_QUERIES)
    rows, seen = [], set()
    for i in range(n * 6):
        if len(rows) >= n:
            break
        r = generate(lm, rng.choice(["where", "how", "when", "what", "can i", "is the"]), 12, 1.1, 8, rng.randint(0, 10 ** 6))
        q = " ".join(r["prompt"] + r["generated"])
        if q in seen or len(q.split()) < 3:
            continue
        seen.add(q)
        rows.append({"text": q, "label": "copied from training" if q in train else "new sentence", "template": "trigram LM, T = 1.1, top-8"})
    return rows


GENERATORS = dict(zip(TYPES, [gen_sentiment, gen_ner, gen_parallel, gen_qa, gen_lm]))


def make_dataset(kind: str, n: int, seed: int = 42, lang: str = "en", negation: bool = False) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = GENERATORS[kind](int(n), rng, lang=lang, negation=negation)
    return pd.DataFrame(rows)


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Dataset Generator — labelled data for your mini-project", "Cross-unit", "Weeks 11–14",
                        "Machine-learning NLP needs <b>labelled data</b>. When real data is scarce, we can make <b>synthetic data</b>: "
                        "<b>templates</b> with slots (<code>{PERSON} joined {ORG}</code>) give perfect labels for free, the "
                        "<b>rule-based translator</b> turns English templates into parallel pairs, and a <b>language model</b> can "
                        "invent new sentences. Synthetic data is cheap but repetitive — a model trained only on it may fail on real "
                        "text, so always test on real examples."))
    with gr.Row():
        with gr.Column(scale=1):
            kind = gr.Radio(TYPES, value=TYPES[0], label="What kind of data?")
            n = gr.Slider(10, 500, value=30, step=10, label="Number of rows")
            seed = gr.Number(value=42, precision=0, label="Random seed (same seed → same data)")
            lang = gr.Radio([("English", "en"), ("Telugu", "te"), ("Hindi", "hi")], value="en",
                            label="Language (sentiment: en/te · parallel pairs: te/hi)")
            neg = gr.Checkbox(label="Add negated sentences (sentiment) — watch the labels flip", value=False)
            btn = gr.Button("Generate dataset ▶", variant="primary", size="lg")
            files = gr.File(label="Download", file_count="multiple")
        with gr.Column(scale=2):
            info = gr.HTML()
            table = gr.Dataframe(wrap=True, max_height=420)
            plot = gr.Plot()
    gr.Markdown(try_this([
        "Generate 60 sentiment sentences. Is the data balanced? Train a Naive Bayes classifier on it in Colab and test it on five sentences you write yourself.",
        "Turn on negation. Why is <i>“The Wi-Fi is not slow”</i> labelled positive? Will a bag-of-words model learn that?",
        "Generate NER data and open the CSV. Check that every B- tag starts an entity and every I- tag continues one.",
        "Generate LM queries. What fraction are new sentences? Are the new ones always grammatical?"]))

    def run(k, nn, sd, lg, ng):
        if k.startswith("Parallel") and lg == "en":
            lg = "te"
        if k.startswith("Sentiment") and lg == "hi":
            return note("Sentiment templates exist for English and Telugu only — add Hindi templates as a mini-project!", "warn"), None, None, None
        df = make_dataset(k, nn, int(sd or 0), lg, ng)
        out_dir = tempfile.mkdtemp(prefix="studio_data_")
        stem = k.split(" ")[0].lower()
        csv_p, json_p = os.path.join(out_dir, f"{stem}_dataset.csv"), os.path.join(out_dir, f"{stem}_dataset.json")
        df.to_csv(csv_p, index=False, encoding="utf-8-sig")
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(df.to_dict("records"), f, ensure_ascii=False, indent=1)
        counts = Counter(df["label"])
        fig = bar_chart(list(counts), list(counts.values()), "Label distribution", "label", "rows")
        msg = note(f"<b>{len(df)}</b> rows · <b>{len(counts)}</b> labels · {df['text' if 'text' in df else df.columns[0]].nunique()} unique "
                   f"texts. The <code>template</code> column shows how each row was made.", "ok")
        if len(df) < nn:
            msg += note(f"Only {len(df)} distinct rows could be made from these templates — add more words or templates.", "warn")
        return msg, df, fig, [csv_p, json_p]

    btn.click(run, [kind, n, seed, lang, neg], [info, table, plot, files])
    return {"load": (run, [kind, n, seed, lang, neg], [info, table, plot, files])}
