"""Tab 6 — Text Generator / Mini-LLM (Unit IV, Week 11): train an n-gram language model, generate text with
temperature and top-k, watch the next-word probabilities, compare smoothing methods with perplexity."""
import math
import random
import re

from bhashasetu.lm.corpus import DOMAIN_QUERIES
from bhashasetu.lm.ngram import BOS, EOS, UNK, NgramLM
from studio.common import bar_chart, clean_text, concept_box, esc, note, table_html, try_this

CORPORA = ["University queries (BhashaSetu, 41 sentences)", "Jane Austen — Emma (Project Gutenberg)",
           "Telugu sentences (NLTK Indian corpus)", "My uploaded .txt file"]
_LM_CACHE = {}
_GPT = {"pipe": None, "error": None}


def load_corpus(name: str, upload_path: str | None = None) -> list[list[str]]:
    """Tokenised sentences (lower-case words) for the chosen corpus."""
    if name.startswith("University"):
        return [s.split() for s in DOMAIN_QUERIES]
    if name.startswith("Jane"):
        from nltk.corpus import gutenberg
        sents = [[w.lower() for w in s if w.isalpha()] for s in gutenberg.sents("austen-emma.txt")]
        return [s for s in sents if len(s) > 2]
    if name.startswith("Telugu"):
        from nltk.corpus import indian
        sents = [[w for w, _ in s if re.search("[అ-హ]", w)] for s in indian.tagged_sents("telugu.pos")]
        return [s for s in sents if len(s) > 2]
    if not upload_path:
        raise ValueError("Upload a .txt file first.")
    import nltk
    with open(upload_path, encoding="utf-8", errors="ignore") as f:
        text = clean_text(f.read())
    sents = [[w.lower() for w in nltk.word_tokenize(s) if w.isalnum()] for s in nltk.sent_tokenize(text)]
    sents = [s for s in sents if len(s) > 1]
    if len(sents) < 5:
        raise ValueError("The file needs at least 5 sentences.")
    return sents


def train(corpus: str, n: int, method: str = "kn", upload_path: str | None = None) -> NgramLM:
    key = (corpus, n, method, upload_path)
    if key not in _LM_CACHE:
        sents = load_corpus(corpus, upload_path)
        _LM_CACHE[key] = NgramLM(sents, n=n, method=method, min_count=1 if len(sents) < 500 else 2)
    return _LM_CACHE[key]


def next_word_dist(lm: NgramLM, history: list[str]) -> dict:
    """P(w | last n-1 words) for every vocabulary word except <unk>."""
    hist = ([BOS] * (lm.n - 1) + history)[-(lm.n - 1):] if lm.n > 1 else []
    probs = {w: lm.prob(w, tuple(hist)) for w in lm.vocab if w != UNK}
    z = sum(probs.values()) or 1.0
    return {w: p / z for w, p in probs.items()}


def generate(lm: NgramLM, prompt: str = "", max_words: int = 20, temperature: float = 1.0, top_k: int = 10,
             seed: int = 7) -> dict:
    """Sample word by word. Returns the words and, for each step, the top candidates before sampling."""
    rng = random.Random(seed)
    words = [lm.map(w) if w in lm.vocab else w for w in clean_text(prompt).lower().split()]
    start = len(words)
    steps = []
    for _ in range(max_words):
        dist = next_word_dist(lm, [w if w in lm.vocab else UNK for w in words])
        ranked = sorted(dist.items(), key=lambda x: -x[1])
        pool = ranked[: top_k] if top_k > 0 else ranked
        t = max(temperature, 0.05)
        weights = [math.exp(math.log(max(p, 1e-12)) / t) for _, p in pool]
        z = sum(weights)
        adjusted = [(w, wt / z) for (w, _), wt in zip(pool, weights)]
        r, acc, choice = rng.random(), 0.0, adjusted[-1][0]
        for w, p in adjusted:
            acc += p
            if r <= acc:
                choice = w
                break
        steps.append({"context": " ".join(words[-(lm.n - 1):]) if lm.n > 1 else "(none)", "candidates": ranked[:10],
                      "adjusted": adjusted[:10], "choice": choice, "p": dist[choice]})
        if choice == EOS:
            break
        words.append(choice)
    return {"prompt": words[:start], "generated": words[start:], "steps": steps}


def perplexity_table(corpus: str, upload_path: str | None = None, seed: int = 1):
    """Held-out perplexity for n = 1..4 and three smoothing methods (lower is better)."""
    sents = load_corpus(corpus, upload_path)
    rng = random.Random(seed)
    sents = sents[:]
    rng.shuffle(sents)
    cut = max(1, int(len(sents) * 0.9))
    tr, te = sents[:cut], sents[cut:]
    rows = []
    for n in (1, 2, 3, 4):
        row = [n]
        for m in ("mle", "addk", "kn"):
            lm = NgramLM(tr, n=n, method=m, min_count=1 if len(tr) < 500 else 2)
            pp = lm.perplexity(te)
            row.append("∞" if math.isinf(pp) else f"{pp:.1f}")
        rows.append(row)
    return rows, len(tr), len(te)


def load_transformer():
    """Load distilgpt2 once (optional; needs the transformers package and internet the first time)."""
    if _GPT["pipe"] is None and _GPT["error"] is None:
        try:
            from transformers import pipeline
            _GPT["pipe"] = pipeline("text-generation", model="distilgpt2")
        except Exception as e:                       # no internet, no package, not enough memory …
            _GPT["error"] = str(e)[:300]
    return _GPT["pipe"]


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Text Generator — a mini language model", "Unit IV", "Week 11",
                        "A <b>language model</b> gives the probability of the next word given the words before it. An <b>n-gram</b> "
                        "model looks at only the last <i>n − 1</i> words. To <b>generate</b> text it repeatedly picks a next word: "
                        "<b>temperature</b> sharpens (low) or flattens (high) the probabilities and <b>top-k</b> keeps only the k best "
                        "candidates. <b>Smoothing</b> gives unseen word sequences a small probability, and <b>perplexity</b> measures "
                        "how surprised the model is by new text (lower is better). Large language models such as GPT do the same "
                        "next-word job with a neural network and a much longer context."))
    with gr.Row():
        with gr.Column(scale=1):
            corpus = gr.Dropdown(CORPORA, value=CORPORA[0], label="Training text")
            upload = gr.File(label="Upload a .txt file (for the last option)", file_types=[".txt"], type="filepath")
            n = gr.Slider(1, 4, value=2, step=1, label="n (words of context = n − 1)")
            prompt = gr.Textbox(label="Start words (optional)", value="where is the")
            with gr.Row():
                temp = gr.Slider(0.1, 2.0, value=1.0, step=0.1, label="Temperature")
                topk = gr.Slider(1, 50, value=10, step=1, label="Top-k")
            with gr.Row():
                length = gr.Slider(3, 40, value=15, step=1, label="Max words")
                seed = gr.Number(value=7, precision=0, label="Random seed")
            gbtn = gr.Button("Generate ▶", variant="primary", size="lg")
            gr.Examples([[CORPORA[0], 2, "where is the", 1.0, 10], [CORPORA[0], 3, "how do i", 0.7, 5],
                         [CORPORA[1], 2, "she was", 1.0, 10], [CORPORA[1], 3, "she was", 0.5, 5],
                         [CORPORA[1], 1, "", 1.0, 50], [CORPORA[2], 2, "", 1.0, 10]],
                        inputs=[corpus, n, prompt, temp, topk], label="Sample settings")
        with gr.Column(scale=2):
            gen_out = gr.HTML()
            step = gr.Slider(1, 2, value=1, step=1, label="Inspect step")
            plot = gr.Plot()
            show = gr.Checkbox(label="Show steps (every candidate list)", value=False)
            with gr.Group(visible=False) as steps_box:
                steps_out = gr.HTML()
    gr.Markdown("### Smoothing and perplexity")
    pbtn = gr.Button("Compare MLE, add-one and Kneser-Ney for n = 1…4 on held-out text ▶")
    ptable = gr.HTML()
    gr.Markdown("### For comparison: a small pretrained transformer (distilgpt2)")
    with gr.Row():
        tprompt = gr.Textbox(label="Start words", value="The students opened the exam paper and", scale=3)
        tbtn = gr.Button("Generate with distilgpt2 ▶", scale=1)
    tout = gr.HTML(note("Optional. The first run downloads about 350 MB (needs internet; works in Colab). "
                        "The rest of the studio works without it.", "info"))
    gr.Markdown(try_this([
        "Generate from Emma with n = 1, then n = 3. Read both outputs aloud: what changes, and why?",
        "Set temperature to 0.1, then 2.0, keeping the same seed. Inspect step 1 each time — how do the bars change?",
        "Run the perplexity comparison. Why is MLE ∞ for n ≥ 2? Why does Kneser-Ney win?",
        "With n = 4 on the 41 university queries, the output often copies a training sentence word for word. Why?"]))
    state = gr.State({"steps": []})

    def run(c, up, nn, p, t, k, L, sd):
        try:
            lm = train(c, int(nn), "kn", up)
        except ValueError as e:
            return note(esc(e), "bad"), gr.update(), None, "", {"steps": []}
        r = generate(lm, p, int(L), float(t), int(k), int(sd or 0))
        words = "".join(f"<span style='color:#64748b'>{esc(w)} </span>" for w in r["prompt"])
        for s, w in zip(r["steps"], r["generated"]):
            shade = max(0.15, min(1.0, s["p"] * 3))
            words += f"<span title='P = {s['p']:.3f}' style='background:rgba(13,116,144,{shade:.2f});color:{'#fff' if shade > .5 else '#0f172a'};border-radius:4px;padding:1px 3px;margin:1px'>{esc(w)}</span> "
        ended = r["steps"] and r["steps"][-1]["choice"] == EOS
        html = (f"<div style='font-size:21px;line-height:2'>{words}{'<b>⏹</b>' if ended else '…'}</div>"
                + note(f"Model: {int(nn)}-gram, Kneser-Ney smoothing, vocabulary {len(lm.vocab):,} words. Darker = more probable word. "
                       f"{'⏹ = the model chose the end-of-sentence symbol.' if ended else ''}", "info"))
        table = "".join(f"<h4>Step {i + 1} — context “{esc(s['context'])}”</h4>" + table_html(
            ["candidate", "P(w | context)", f"after temperature {t} & top-{k}"],
            [[w, f"{p:.4f}", f"{dict(s['adjusted']).get(w, 0):.4f}"] for w, p in s["candidates"]],
            {i2 for i2, (w, _) in enumerate(s["candidates"]) if w == s["choice"]}) for i, s in enumerate(r["steps"]))
        st = {"steps": r["steps"]}
        return html, gr.update(maximum=max(len(r["steps"]), 2), value=1), step_plot(st, 1), table, st

    def step_plot(st, i):
        if not st["steps"]:
            return None
        i = max(1, min(int(i), len(st["steps"])))
        s = st["steps"][i - 1]
        labels = ["⏹ end" if w == EOS else w for w, _ in s["candidates"]]
        choice = "⏹ end" if s["choice"] == EOS else s["choice"]
        return bar_chart(labels, [p for _, p in s["candidates"]], f"Step {int(i)}: next word after “{s['context']}” → chose “{choice}”",
                         "", "probability", highlight={labels.index(choice)} if choice in labels else set())

    def ppl(c, up):
        try:
            rows, ntr, nte = perplexity_table(c, up)
        except ValueError as e:
            return note(esc(e), "bad")
        return table_html(["n", "MLE (no smoothing)", "Add-one (Laplace)", "Kneser-Ney"], rows) + note(
            f"Trained on {ntr} sentences, tested on {nte} unseen sentences. ∞ means some test n-gram never appeared in "
            "training, so MLE gave it probability 0. Lower perplexity = better prediction.", "info")

    def gpt(p):
        pipe = load_transformer()
        if pipe is None:
            return note(f"distilgpt2 could not be loaded here ({esc(_GPT['error'])}). In Colab run "
                        "<code>!pip install transformers</code> and try again.", "warn")
        out = pipe(p, max_new_tokens=30, do_sample=True, temperature=0.8, top_k=50, num_return_sequences=1)[0]["generated_text"]
        return f"<div style='font-size:20px'><span style='color:#64748b'>{esc(p)}</span>{esc(out[len(p):])}</div>" + note(
            "distilgpt2 has 82 million parameters and was trained on about 8 million web pages; it predicts sub-word tokens "
            "using the whole context, not just the last few words.", "info")

    gbtn.click(run, [corpus, upload, n, prompt, temp, topk, length, seed], [gen_out, step, plot, steps_out, state])
    step.release(step_plot, [state, step], plot)
    pbtn.click(ppl, [corpus, upload], ptable)
    tbtn.click(gpt, tprompt, tout)
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    return {"load": (run, [corpus, upload, n, prompt, temp, topk, length, seed], [gen_out, step, plot, steps_out, state])}
