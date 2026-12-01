"""Tab 2 — Parse Tree Visualiser (Unit II, Weeks 3–4): every parse tree, the CYK chart filling step by step,
and how ambiguity grows."""
import time

from nltk import CFG, ChartParser

from bhashasetu.parser.cyk import QUERY_GRAMMAR
from studio.common import bar_chart, concept_box, esc, note, table_html, trees_gallery, try_this

TELESCOPE = """S   -> NP VP
NP  -> Det N | Det N PP | 'I'
VP  -> V NP | VP PP
PP  -> P NP
Det -> 'the' | 'a' | 'my'
N   -> 'man' | 'telescope' | 'park' | 'dog' | 'hill'
V   -> 'saw'
P   -> 'with' | 'in' | 'on'"""

CLASSROOM = """S   -> NP VP
NP  -> Det N | Det N PP | N
VP  -> V NP | V NP PP
PP  -> P NP
Det -> 'the' | 'a'
N   -> 'student' | 'exam' | 'hall' | 'pen' | 'Ravi'
V   -> 'wrote'
P   -> 'in' | 'with'"""

SAMPLES = [
    ["Telescope (PP attachment)", TELESCOPE, "I saw the man with the telescope"],
    ["Two prepositional phrases", TELESCOPE, "I saw the man in the park with a telescope"],
    ["Classroom grammar", CLASSROOM, "the student wrote the exam in the hall with a pen"],
    ["BhashaSetu query grammar", QUERY_GRAMMAR.strip(), "when is the semester exam"],
]
GROWTH_PPS = ["in the park", "with a telescope", "on the hill", "with a dog", "in the park"]
MAX_TREES = 12


def load_grammar(text: str) -> CFG:
    return CFG.fromstring(text)


def words_of(sentence: str) -> list[str]:
    return [w.strip("?.,!") for w in sentence.split() if w.strip("?.,!")]


def all_parses(grammar_text: str, sentence: str, limit: int = 200):
    """(trees, missing_words). Words are matched exactly first, then in lower case."""
    g = load_grammar(grammar_text)
    vocab = {t for p in g.productions() for t in p.rhs() if isinstance(t, str)}
    words = [w if w in vocab else w.lower() for w in words_of(sentence)]
    missing = [w for w in words if w not in vocab]
    if missing:
        return [], missing
    trees = []
    for t in ChartParser(g).parse(words):
        trees.append(t)
        if len(trees) >= limit:
            break
    return trees, []


def cyk_steps(grammar_text: str, sentence: str):
    """Fill the CYK chart on the grammar's Chomsky normal form, recording one step per new entry.

    Returns (words, steps, helper_names) where each step is (i, j, symbol, explanation)."""
    cnf = load_grammar(grammar_text).chomsky_normal_form()
    helpers, names = {}, {}

    def name(sym):
        s = str(sym)
        if "@" in s or "$" in s:
            if s not in helpers:
                helpers[s] = f"H{len(helpers) + 1}"
                names[helpers[s]] = s.split("@")[0] + " (part)"
            return helpers[s]
        return s

    lex, unary, binary = {}, [], []
    for p in cnf.productions():
        rhs = p.rhs()
        if len(rhs) == 1 and isinstance(rhs[0], str):
            lex.setdefault(rhs[0], []).append(name(p.lhs()))
            lex.setdefault(rhs[0].lower(), []).append(name(p.lhs()))
        elif len(rhs) == 1:
            unary.append((name(p.lhs()), name(rhs[0])))
        else:
            binary.append((name(p.lhs()), name(rhs[0]), name(rhs[1])))
    words = words_of(sentence)
    n = len(words)
    chart = {(i, j): [] for i in range(n) for j in range(i + 1, n + 1)}
    steps = []

    def add(i, j, A, why):
        if A not in chart[(i, j)]:
            chart[(i, j)].append(A)
            steps.append((i, j, A, why))
            for X, B in unary:                       # unit rules X -> A
                if B == A:
                    add(i, j, X, f"{X} → {A}")

    for i, w in enumerate(words):
        for A in dict.fromkeys(lex.get(w, [])):
            add(i, i + 1, A, f"{A} → '{w}'")
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            for k in range(i + 1, j):
                for A, B, C in binary:
                    if B in chart[(i, k)] and C in chart[(k, j)]:
                        add(i, j, A, f"{A} → {B} {C}  (split after '{words[k - 1]}')")
    return words, steps, names


def chart_html(words, steps, upto: int) -> str:
    """The CYK table after the first `upto` steps; the newest entry is highlighted."""
    n = len(words)
    cells = {}
    for s, (i, j, A, _) in enumerate(steps[:upto]):
        cells.setdefault((i, j), []).append((A, s == upto - 1))
    head = "<th>start ↓ / end →</th>" + "".join(f"<th>{j}<br><span style='font-weight:400'>{esc(words[j - 1])}</span></th>"
                                                for j in range(1, n + 1))
    body = ""
    for i in range(n):
        row = f"<th>{i}<br><span style='font-weight:400'>{esc(words[i])}</span></th>"
        for j in range(1, n + 1):
            if j <= i:
                row += '<td style="background:#f8fafc"></td>'
                continue
            items = cells.get((i, j), [])
            row += "<td>" + " ".join(f'<span class="cell{" new" if new else ""}">{esc(a)}</span>' for a, new in items) + "</td>"
        body += f"<tr>{row}</tr>"
    last = ""
    if 0 < upto <= len(steps):
        i, j, A, why = steps[upto - 1]
        last = note(f"<b>Step {upto} of {len(steps)}:</b> cell ({i}, {j}) = words “{esc(' '.join(words[i:j]))}” "
                    f"→ added <b>{esc(A)}</b> because {esc(why)}", "info")
    done = ""
    if upto == len(steps):
        ok = "S" in [a for a, _ in cells.get((0, n), [])]
        done = note("✅ <b>S</b> is in the top-right cell: the whole sentence is grammatical." if ok else
                    "❌ No <b>S</b> in the top-right cell: the grammar cannot derive this sentence.", "ok" if ok else "bad")
    return last + f'<table class="studio-table">{"<thead><tr>" + head + "</tr></thead>"}<tbody>{body}</tbody></table>' + done


def ambiguity_growth(grammar_text: str = TELESCOPE, base: str = "I saw the man"):
    """Number of parses as prepositional phrases are added one by one."""
    labels, counts, sent = [], [], base
    for k in range(len(GROWTH_PPS) + 1):
        trees, missing = all_parses(grammar_text, sent, limit=1000)
        labels.append(f"{k} PP")
        counts.append(len(trees))
        if k < len(GROWTH_PPS):
            sent += " " + GROWTH_PPS[k]
    return labels, counts, sent


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Parse Tree Visualiser — grammars, parsing and ambiguity", "Unit II", "Weeks 3–4",
                        "A <b>context-free grammar</b> (CFG) is a set of rewrite rules such as <code>S → NP VP</code>. A <b>parser</b> "
                        "uses the rules to find every tree that produces the sentence. If there is more than one tree, the sentence is "
                        "<b>ambiguous</b>. The <b>CYK chart parser</b> fills a table bottom-up: short spans first, then longer spans "
                        "built from two shorter ones."))
    with gr.Row():
        grammar = gr.Textbox(label="Grammar (one rule per line; words in quotes)", lines=12, value=TELESCOPE, elem_classes="mono")
        with gr.Column():
            sent = gr.Textbox(label="Sentence", value="I saw the man with the telescope")
            btn = gr.Button("Parse ▶", variant="primary", size="lg")
            summary = gr.HTML()
            gr.Examples([[g, x] for _, g, x in SAMPLES], inputs=[grammar, sent], example_labels=[f"{n}: {x}" for n, _, x in SAMPLES],
                        label="Sample grammars and sentences")
    trees_out = gr.HTML()
    gr.Markdown("### CYK chart — watch the table fill")
    with gr.Row():
        step = gr.Slider(0, 1, value=0, step=1, label="Step")
        prev_b, next_b, play_b = gr.Button("◀ Back"), gr.Button("Next step ▶"), gr.Button("Auto-play ⏵", variant="secondary")
    chart_out = gr.HTML()
    show = gr.Checkbox(label="Show steps (grammar in Chomsky normal form and the full step list)", value=False)
    with gr.Group(visible=False) as steps_box:
        steps_out = gr.HTML()
    gr.Markdown("### How fast does ambiguity grow?")
    grow_b = gr.Button("Count parses as prepositional phrases are added (telescope grammar)")
    grow_plot = gr.Plot()
    grow_note = gr.HTML()
    gr.Markdown(try_this([
        "Parse <i>I saw the man with the telescope</i>. Which tree means <i>I used the telescope</i>? Which rule creates the other tree?",
        "Delete <code>| VP PP</code> from the grammar and parse again. How many trees now, and which meaning is lost?",
        "Add the word <i>girl</i> to the grammar so that <i>I saw the girl on the hill</i> parses.",
        "Run the ambiguity counter. Predict the next number before you look. Then add the rule <code>NP -&gt; NP PP</code> and run it again: why does the count grow even faster?"]))
    state = gr.State({"words": [], "steps": []})

    def parse(g, s):
        try:
            trees, missing = all_parses(g, s)
        except ValueError as e:
            return note(f"Grammar error: {esc(e)}", "bad"), "", gr.update(maximum=1, value=0), "", "", {"words": [], "steps": []}
        if missing:
            msg = note(f"These words are not in the grammar: <b>{esc(', '.join(missing))}</b>. Add a rule such as "
                       f"<code>N -&gt; '{esc(missing[0])}'</code>.", "bad")
            return msg, "", gr.update(maximum=1, value=0), "", "", {"words": [], "steps": []}
        if not trees:
            summ = note("0 parses — the grammar has all the words but cannot combine them into an S.", "bad")
        else:
            kind = "unambiguous" if len(trees) == 1 else "AMBIGUOUS"
            summ = note(f"<span class='big'>{len(trees)}{'+' if len(trees) >= 200 else ''} parse tree(s)</span> — the sentence is "
                        f"<b>{kind}</b> for this grammar.", "ok" if len(trees) == 1 else "warn")
        shown = trees[:MAX_TREES]
        gallery = trees_gallery(shown, highlight={"PP"}) + (note(f"Showing the first {MAX_TREES} trees.") if len(trees) > MAX_TREES else "")
        words, steps, names = cyk_steps(g, s)
        cnf = load_grammar(g).chomsky_normal_form()
        legend = ", ".join(f"{k} = {v}" for k, v in names.items()) or "none"
        detail = (f"<p><b>Helper symbols created by the CNF conversion:</b> {esc(legend)}</p>"
                  + table_html(["#", "cell (start, end)", "words", "added", "why"],
                               [[k + 1, f"({i}, {j})", " ".join(words[i:j]), A, why] for k, (i, j, A, why) in enumerate(steps)])
                  + f"<details><summary>Grammar in Chomsky normal form ({len(cnf.productions())} rules)</summary><pre>"
                  + esc("\n".join(sorted(str(p) for p in cnf.productions()))) + "</pre></details>")
        st = {"words": words, "steps": steps}
        return summ, gallery, gr.update(maximum=max(len(steps), 1), value=len(steps)), chart_html(words, steps, len(steps)), detail, st

    def show_step(k, st):
        return chart_html(st["words"], st["steps"], int(k)) if st["words"] else ""

    def move(k, st, d):
        k = max(0, min(len(st["steps"]), int(k) + d))
        return k, show_step(k, st)

    def play(st):
        for k in range(len(st["steps"]) + 1):
            yield k, chart_html(st["words"], st["steps"], k)
            time.sleep(0.6)

    def grow():
        labels, counts, sent_ = ambiguity_growth()
        fig = bar_chart(labels, counts, "Parses of “I saw the man …” with more PPs", "prepositional phrases added", "number of parse trees")
        doubles = all(b == 2 * a for a, b in zip(counts, counts[1:]))
        why = ("The count <b>doubles</b> with every PP: in this grammar each new PP can attach either to the noun just before it "
               "(<code>NP → Det N PP</code>) or to the whole verb phrase (<code>VP → VP PP</code>)." if doubles else
               "Each new PP can attach to several earlier phrases, so the number of trees multiplies.")
        return fig, note(f"Longest sentence: <i>{esc(sent_)}</i>. Counts: {', '.join(map(str, counts))}. {why} "
                         "A real parser must choose one tree — that is the job of the preferences in the Shift-Reduce tab.", "info")

    outs = [summary, trees_out, step, chart_out, steps_out, state]
    btn.click(parse, [grammar, sent], outs)
    sent.submit(parse, [grammar, sent], outs)
    step.release(show_step, [step, state], chart_out)
    next_b.click(lambda k, s: move(k, s, 1), [step, state], [step, chart_out])
    prev_b.click(lambda k, s: move(k, s, -1), [step, state], [step, chart_out])
    play_b.click(play, state, [step, chart_out])
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    grow_b.click(grow, None, [grow_plot, grow_note])
    return {"load": (parse, [grammar, sent], outs)}
