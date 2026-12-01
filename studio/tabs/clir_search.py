"""Tab 9 — Cross-Lingual Search (Unit V, Week 14): a Telugu or English query searches English and Telugu notices.
Shows query translation, term weights (BM25, an improved TF-IDF), per-language rankings, the merged result list and
an evaluation of translation on/off."""
import math
from collections import Counter

from bhashasetu.clir.collection import DOCS, QUERIES
from bhashasetu.clir.engine import BilingualSearch, preprocess
from bhashasetu.mt.query_translate import translate_query, translate_word
from bhashasetu.pipeline.normalize import detect_script, tokenize
from studio.common import bar_chart, concept_box, esc, note, table_html, try_this

ENGINE = BilingualSearch(DOCS)
SAMPLES = ["హాస్టల్ ఫీజు ఎంత", "సెమిస్టర్ పరీక్ష ఎప్పుడు", "లైబ్రరీ ఎప్పుడు తెరిచి ఉంటుంది", "how much is the hostel fee",
           "when will results be announced", "బస్సు ఫీజు ఎంత"]


def term_scores(q_terms, lang):
    """BM25 score of every document in `lang`, split into the contribution of each query term (same formula as the engine)."""
    e = ENGINE
    out = {}
    for d, ts in e.terms.items():
        if e.docs[d][0] != lang:
            continue
        tf, dl, parts = Counter(ts), len(ts), {}
        for t in q_terms:
            if t in tf:
                idf = math.log(1 + (e.N - e.df[t] + 0.5) / (e.df[t] + 0.5))
                parts[t] = idf * tf[t] * (e.k1 + 1) / (tf[t] + e.k1 * (1 - e.b + e.b * dl / e.avgdl))
        if parts:
            out[d] = parts
    return out


def search_steps(query: str, translate: bool = True, k: int = 5) -> dict:
    lang = detect_script(query)
    steps = {"lang": lang, "translation": [], "en_terms": [], "te_terms": [], "lists": {}, "merged": []}
    if lang == "te":
        steps["te_terms"] = preprocess(query)
        steps["translation"] = [(w, translate_word(w) or "— (no content word)") for w in tokenize(query) if w not in "?.!"]
        if translate:
            steps["en_terms"] = preprocess(" ".join(translate_query(query)))
        langs = [("te", steps["te_terms"])] + ([("en", steps["en_terms"])] if translate else [])
    else:
        steps["en_terms"] = preprocess(query)
        langs = [("en", steps["en_terms"])]
    merged = {}
    for L, terms in langs:
        parts = term_scores(terms, L)
        totals = {d: sum(p.values()) for d, p in parts.items()}
        steps["lists"][L] = sorted(((d, totals[d], parts[d]) for d in totals), key=lambda x: -x[1])
        hi = max(totals.values(), default=0)
        for d, s in totals.items():
            merged[d] = s / hi
    steps["merged"] = sorted(merged.items(), key=lambda x: -x[1])[:k]
    steps["idf"] = {t: math.log(1 + (ENGINE.N - ENGINE.df[t] + 0.5) / (ENGINE.df[t] + 0.5))
                    for t in set(steps["en_terms"]) | set(steps["te_terms"]) if ENGINE.df[t]}
    return steps


def evaluate(translate: bool, k: int = 3) -> tuple[list, float, float]:
    """Precision@k and recall@k over the Telugu test queries, with and without query translation."""
    rows, ps, rs = [], [], []
    for qid, q, rel in QUERIES:
        if detect_script(q) != "te":
            continue
        got = [d for d, _ in search_steps(q, translate, k)["merged"]]
        hit = len(set(got) & rel)
        ps.append(hit / k)
        rs.append(hit / len(rel))
        rows.append([qid, q, ", ".join(sorted(rel)), ", ".join(got) or "—", f"{hit}/{len(rel)}"])
    return rows, sum(ps) / len(ps), sum(rs) / len(rs)


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Cross-Lingual Search — ask in Telugu, find English notices", "Unit V", "Week 14",
                        "<b>Cross-lingual information retrieval (CLIR)</b> finds documents written in a different language from the "
                        "query. BhashaSetu searches Telugu notices with the Telugu words directly, and English notices after "
                        "<b>translating the query</b> word by word (IBM Model 1). Each document gets a <b>BM25</b> score — an "
                        "improved TF-IDF: a word counts more if it is frequent in the document (TF) and rare in the collection "
                        "(IDF). Scores from the two languages are scaled to 0–1 and merged into one list."))
    with gr.Row():
        q = gr.Textbox(label="Query (Telugu or English)", value=SAMPLES[0], scale=3)
        tr = gr.Checkbox(label="Translate the query (CLIR on)", value=True, scale=1)
        btn = gr.Button("Search ▶", variant="primary", scale=1)
    gr.Examples([[s] for s in SAMPLES], inputs=q, label="Sample queries")
    trans_out = gr.HTML()
    with gr.Row():
        results = gr.HTML()
        plot = gr.Plot()
    show = gr.Checkbox(label="Show steps (term weights, per-language rankings)", value=False)
    with gr.Group(visible=False) as steps_box:
        steps_out = gr.HTML()
    gr.Markdown("### Does query translation help? (7 Telugu test queries)")
    ebtn = gr.Button("Evaluate with translation ON vs OFF ▶")
    eval_out = gr.HTML()
    with gr.Accordion("The document collection (22 sample notices)", open=False):
        gr.HTML(table_html(["id", "language", "text"], [list(d) for d in DOCS]))
    gr.Markdown(try_this([
        "Search <i>హాస్టల్ ఫీజు ఎంత</i> with translation ON and then OFF. Which English notice disappears, and why?",
        "Look at the translation step: why does <i>ఎంత</i> (how much) give no search term?",
        "Search <i>bus fee</i> with Show steps on. Why does <i>fee</i> add less to the score than <i>bus</i>? (Hint: IDF.) And why is <i>bus</i> stored as <i>bu</i>?",
        "Run the evaluation. By how much does translation improve recall? Find a query whose top 3 still contains a wrong notice, and explain why it was ranked there."]))

    def run(query, t):
        s = search_steps(query, t)
        th = ""
        if s["lang"] == "te":
            th = "<p><b>Step 1 — translate each Telugu word (IBM Model 1 + fallback dictionary):</b></p>" + \
                 "<div class='chips'>" + "".join(f"<span class='chip' style='background:#ecfeff'><span class='chip-w'>{esc(a)}</span>"
                                                 f"<span class='chip-l'>{esc(b)}</span></span>" for a, b in s["translation"]) + "</div>"
            th += note(f"Telugu search terms (stems): <b>{esc(' · '.join(s['te_terms']))}</b> &nbsp; | &nbsp; English search terms "
                       f"(stemmed): <b>{esc(' · '.join(s['en_terms'])) if t else 'translation is OFF'}</b>", "info")
        else:
            th = note(f"English query. Search terms after stop-word removal and stemming: <b>{esc(' · '.join(s['en_terms']))}</b>", "info")
        if not s["merged"]:
            return th, note("No notice matched any search term.", "bad"), None, ""
        docs = dict((d, (l, txt)) for d, l, txt in DOCS)
        res = "".join(f"<div class='note note-{'ok' if i == 0 else 'info'}'><b>{i + 1}. {d}</b> "
                      f"<span style='color:#0e7490'>[{'Telugu' if docs[d][0] == 'te' else 'English'} · score {sc:.2f}]</span><br>"
                      f"{esc(docs[d][1])}</div>" for i, (d, sc) in enumerate(s["merged"]))
        fig = bar_chart([d for d, _ in s["merged"]], [sc for _, sc in s["merged"]], "Merged scores (each language scaled to 0–1)",
                        "", "score", highlight={0})
        steps = "<p><b>IDF of each search term</b> (rarer word → bigger weight):</p>" + table_html(
            ["term", "documents containing it", "IDF"], [[t, ENGINE.df[t], f"{v:.2f}"] for t, v in sorted(s["idf"].items(), key=lambda x: -x[1])])
        for L, lst in s["lists"].items():
            steps += f"<p><b>BM25 ranking — {'Telugu' if L == 'te' else 'English'} notices:</b></p>" + table_html(
                ["doc", "BM25", "contribution of each term"], [[d, f"{tot:.2f}", ", ".join(f"{k}: {v:.2f}" for k, v in parts.items())]
                                                               for d, tot, parts in lst])
        return th, res, fig, steps

    def ev():
        on, p_on, r_on = evaluate(True)
        _, p_off, r_off = evaluate(False)
        return note(f"Precision@3: <b>{p_off:.2f}</b> without translation → <b>{p_on:.2f}</b> with translation. "
                    f"Recall@3: <b>{r_off:.2f}</b> → <b>{r_on:.2f}</b>.", "ok" if r_on > r_off else "warn") + \
            table_html(["query", "text", "relevant", "top 3 (translation ON)", "found"], on)

    btn.click(run, [q, tr], [trans_out, results, plot, steps_out])
    q.submit(run, [q, tr], [trans_out, results, plot, steps_out])
    ebtn.click(ev, None, eval_out)
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run, [q, tr], [trans_out, results, plot, steps_out])}
