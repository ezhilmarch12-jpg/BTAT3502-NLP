"""Tab 8 — Summariser (Unit V, Week 13): extractive summarization with Lead-k, Luhn and TextRank — sentence scores,
highlighted sentences, the TextRank similarity graph and ROUGE against a human summary."""
import json
import math
from collections import Counter

import networkx as nx
import nltk

from bhashasetu.summarizer.extractive import _words, rouge_n, summarize
from studio.common import asset, bar_chart, concept_box, esc, note, table_html, try_this

ARTICLES = json.load(open(asset("sample_articles.json"), encoding="utf-8"))
METHODS = {"Lead-k (first k sentences)": "lead", "Luhn (word frequency)": "luhn", "TextRank (graph centrality)": "textrank"}


def sentence_scores(text: str, method: str):
    """Per-sentence scores using the same formulas as bhashasetu.summarizer.extractive."""
    sents = nltk.sent_tokenize(text)
    if method == "lead":
        return sents, [1.0 / (i + 1) for i in range(len(sents))], None, {}
    if method == "luhn":
        freq = Counter(w for s in sents for w in _words(s))
        scores = [sum(freq[w] for w in _words(s)) / max(len(_words(s)), 1) for s in sents]
        return sents, scores, None, dict(freq.most_common(12))
    bags = [set(_words(s)) for s in sents]
    G = nx.Graph()
    G.add_nodes_from(range(len(sents)))
    for i in range(len(sents)):
        for j in range(i + 1, len(sents)):
            inter = len(bags[i] & bags[j])
            if inter:
                G.add_edge(i, j, weight=inter / (math.log(len(bags[i]) + 1) + math.log(len(bags[j]) + 1)))
    rank = nx.pagerank(G, weight="weight")
    return sents, [rank[i] for i in range(len(sents))], G, {}


def summarise(text: str, method: str, k: int) -> dict:
    sents, scores, G, freq = sentence_scores(text, method)
    chosen = sorted(sorted(range(len(sents)), key=lambda i: -scores[i])[:k]) if method != "lead" else list(range(min(k, len(sents))))
    summary = " ".join(sents[i] for i in chosen)
    return {"sentences": sents, "scores": scores, "chosen": chosen, "summary": summary, "graph": G, "freq": freq,
            "package_summary": summarize(text, k=k, method=method)}


def graph_figure(G, chosen, scores):
    import plotly.graph_objects as go
    pos = nx.circular_layout(G)
    ex, ey, mid_x, mid_y, mid_t = [], [], [], [], []
    for a, b, d in G.edges(data=True):
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
        mid_x.append((pos[a][0] + pos[b][0]) / 2)
        mid_y.append((pos[a][1] + pos[b][1]) / 2)
        mid_t.append(f"S{a + 1}–S{b + 1}: similarity {d['weight']:.2f}")
    hi = max(scores) or 1
    fig = go.Figure([
        go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#94a3b8", width=1.5), hoverinfo="skip"),
        go.Scatter(x=mid_x, y=mid_y, mode="markers", marker=dict(size=6, color="rgba(0,0,0,0)"), text=mid_t, hoverinfo="text"),
        go.Scatter(x=[pos[i][0] for i in G.nodes], y=[pos[i][1] for i in G.nodes], mode="markers+text",
                   text=[f"S{i + 1}" for i in G.nodes], textposition="middle center",
                   marker=dict(size=[24 + 40 * scores[i] / hi for i in G.nodes],
                               color=["#d97706" if i in chosen else "#0d7490" for i in G.nodes]),
                   textfont=dict(color="white", size=13), hovertext=[f"S{i + 1}: score {scores[i]:.3f}" for i in G.nodes],
                   hoverinfo="text")])
    fig.update_layout(title="TextRank graph: sentences linked when they share words (bigger = more central; orange = chosen)",
                      showlegend=False, height=430, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    return fig


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Summariser — choosing the most important sentences", "Unit V", "Week 13",
                        "<b>Extractive summarization</b> copies the most important sentences. <b>Lead-k</b> just takes the first k "
                        "(news writers put key facts first). <b>Luhn</b> scores a sentence by how frequent its content words are in "
                        "the whole text. <b>TextRank</b> builds a graph where sentences that share words are linked, and ranks them "
                        "like Google's PageRank — a sentence is important if it is similar to many important sentences. <b>ROUGE</b> "
                        "compares the summary with a human one by counting shared words."))
    with gr.Row():
        with gr.Column(scale=3):
            text = gr.Textbox(label="Article", lines=9, value=ARTICLES[0]["text"])
            ref = gr.Textbox(label="Human reference summary (for ROUGE, optional)", lines=2, value=ARTICLES[0]["reference"])
            gr.Examples([[a["text"], a["reference"]] for a in ARTICLES], inputs=[text, ref],
                        example_labels=[a["title"] for a in ARTICLES], label="Sample articles")
        with gr.Column(scale=1):
            method = gr.Radio(list(METHODS), value="Luhn (word frequency)", label="Method")
            k = gr.Slider(1, 5, value=2, step=1, label="Sentences in the summary (k)")
            btn = gr.Button("Summarise ▶", variant="primary", size="lg")
            cmp_btn = gr.Button("Compare all three methods (ROUGE)")
    summary = gr.HTML()
    highlighted = gr.HTML()
    with gr.Row():
        bars = gr.Plot()
        graph = gr.Plot()
    show = gr.Checkbox(label="Show steps (score table and word frequencies)", value=False)
    with gr.Group(visible=False) as steps_box:
        steps_out = gr.HTML()
    cmp_out = gr.HTML()
    gr.Markdown(try_this([
        "Summarise the library notice with Lead-2, Luhn and TextRank. Which one matches the human summary best? Use the compare button.",
        "With TextRank, hover over the graph. Why is the chosen sentence connected to so many others?",
        "Paste a news article from today's paper. Does Lead-3 do better on news than on the solar-panel text? Why?",
        "Luhn gives long sentences no advantage — it divides by sentence length. Find the line of code that does this."]))

    def run(t, r, m, kk):
        if len(nltk.sent_tokenize(t)) < 2:
            return note("Paste a text with at least two sentences.", "bad"), "", None, None, ""
        res = summarise(t, METHODS[m], int(kk))
        same = res["summary"] == res["package_summary"]
        head = f"<div style='font-size:19px;line-height:1.6' class='note note-ok'><b>Summary ({len(res['chosen'])} sentences):</b><br>{esc(res['summary'])}</div>"
        if r.strip():
            r1, r2 = rouge_n(res["summary"], r, 1), rouge_n(res["summary"], r, 2)
            head += note(f"ROUGE-1 F1 = <b>{r1['F1']:.2f}</b> (P {r1['P']:.2f}, R {r1['R']:.2f}) · ROUGE-2 F1 = <b>{r2['F1']:.2f}</b>", "info")
        if not same:
            head += note("Note: the BhashaSetu package returned a different summary (a tie in the scores).", "warn")
        hl = "<p><b>The article, with the chosen sentences highlighted:</b></p><p style='font-size:17px;line-height:1.8'>" + " ".join(
            f"<span class='{'hl-sent' if i in res['chosen'] else 'dim-sent'}'><sup>S{i + 1}</sup> {esc(s)}</span>"
            for i, s in enumerate(res["sentences"])) + "</p>"
        labels = [f"S{i + 1}" for i in range(len(res["sentences"]))]
        ytitle = {"lead": "position score (1 / position)", "luhn": "average word frequency", "textrank": "PageRank score"}[METHODS[m]]
        fig = bar_chart(labels, res["scores"], f"Sentence scores — {m}", "sentence", ytitle, highlight=set(res["chosen"]))
        g = graph_figure(res["graph"], res["chosen"], res["scores"]) if res["graph"] is not None else None
        steps = table_html(["#", "sentence", "score", "chosen"],
                           [[f"S{i + 1}", s, f"{sc:.3f}", "✔" if i in res["chosen"] else ""] for i, (s, sc) in
                            enumerate(zip(res["sentences"], res["scores"]))], set(res["chosen"]))
        if res["freq"]:
            steps += "<p><b>Most frequent content words (stop words removed):</b> " + esc(", ".join(f"{w} ({c})" for w, c in res["freq"].items())) + "</p>"
        return head, hl, fig, g, steps

    def compare(t, r, kk):
        if not r.strip():
            return note("Add a human reference summary to compare the methods.", "warn")
        rows = []
        for name, m in METHODS.items():
            s = summarise(t, m, int(kk))["summary"]
            rows.append([name, f"{rouge_n(s, r, 1)['F1']:.3f}", f"{rouge_n(s, r, 2)['F1']:.3f}"])
        best = max(range(3), key=lambda i: float(rows[i][1]))
        return table_html(["method", "ROUGE-1 F1", "ROUGE-2 F1"], rows, {best})

    btn.click(run, [text, ref, method, k], [summary, highlighted, bars, graph, steps_out])
    cmp_btn.click(compare, [text, ref, k], cmp_out)
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run, [text, ref, method, k], [summary, highlighted, bars, graph, steps_out])}
