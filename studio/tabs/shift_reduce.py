"""Tab 4 — Shift-Reduce Simulator (Unit III, Weeks 7–9): deterministic parsing step by step, garden-path failures,
human attachment preferences and gap threading for wh-questions."""
import time

import nltk
from nltk import CFG, ChartParser, Tree

from bhashasetu.parser.gaps import locate_gap
from studio.common import concept_box, esc, note, table_html, tree_svg, try_this

SR_GRAMMAR = """S     -> NP VP
NP    -> Det N | NP RC | Det N PP | 'I' | 'Ravi'
RC    -> Vpart PP
VP    -> V | V NP | V PP | V NP PP
PP    -> P NP
Det   -> 'the' | 'a'
N     -> 'horse' | 'barn' | 'man' | 'dog' | 'park' | 'form' | 'office' | 'student'
V     -> 'raced' | 'fell' | 'saw' | 'barked' | 'submitted'
Vpart -> 'raced'
P     -> 'past' | 'in' | 'to' | 'with'"""

SR_SAMPLES = [
    ["the dog barked", "greedy"],
    ["the man saw the dog", "greedy"],
    ["the man saw the dog", "lookahead"],
    ["Ravi submitted the form to the office", "lookahead"],
    ["the horse raced past the barn", "lookahead"],
    ["the horse raced past the barn fell", "lookahead"],
]

ATTACH_GRAMMAR = """S   -> NP VP
NP  -> Det N | NP PP | 'I' | 'Ravi'
VP  -> V NP | V NP PP
PP  -> P NP
Det -> 'the' | 'a'
N   -> 'man' | 'telescope' | 'student' | 'book' | 'shelf' | 'library' | 'girl' | 'hill'
V   -> 'saw' | 'put' | 'read'
P   -> 'with' | 'on' | 'in'"""
ATTACH_SAMPLES = ["I saw the man with the telescope", "Ravi read the book on the shelf", "I saw the girl on the hill"]
GAP_SAMPLES = ["What did Ravi submit to the office?", "Who did the student meet?", "What can I download from the portal?",
               "Who did Ravi give the form to?"]


# ----------------------------------------------------------------------------------------------- shift-reduce
def _rules(grammar_text):
    g = CFG.fromstring(grammar_text)
    lex, phrase = {}, []
    for p in g.productions():
        rhs = [str(x) if not isinstance(x, str) else x for x in p.rhs()]
        if len(rhs) == 1 and isinstance(p.rhs()[0], str):
            lex.setdefault(p.rhs()[0], []).append(str(p.lhs()))
        else:
            phrase.append((str(p.lhs()), [str(x) for x in p.rhs()]))
    return lex, phrase


def _first_sets(phrase, lex):
    """FIRST(X): the word categories that can begin an X (used by the one-word lookahead)."""
    cats = {c for cs in lex.values() for c in cs}
    first = {c: {c} for c in cats}
    for lhs, _ in phrase:
        first.setdefault(lhs, set())
    changed = True
    while changed:
        changed = False
        for lhs, rhs in phrase:
            add = first.get(rhs[0], set()) - first[lhs]
            if add:
                first[lhs] |= add
                changed = True
    return first


def shift_reduce(grammar_text: str, sentence: str, mode: str = "greedy") -> dict:
    """Deterministic shift-reduce parsing. Each word gets its FIRST category in the grammar (no backtracking).

    greedy:    reduce whenever the top of the stack matches a rule (longest rule first), otherwise shift.
    lookahead: before reducing A → α, peek at the next word; if a longer rule continues α with something that can start
               with that word's category, shift instead (one-word lookahead, like Marcus's parser)."""
    lex, phrase = _rules(grammar_text)
    first = _first_sets(phrase, lex)
    words = [w.strip("?.!,") for w in sentence.split() if w.strip("?.!,")]
    missing = [w for w in words if w not in lex]
    if missing:
        return {"steps": [], "ok": False, "missing": missing, "tree": None}
    stack, buf, steps = [], list(words), []

    def snapshot(action, detail):
        steps.append({"stack": [t.label() if isinstance(t, Tree) else t for t in stack], "buffer": list(buf),
                      "action": action, "detail": detail})

    snapshot("start", "Stack empty, all words in the buffer.")
    for _ in range(200):
        done = False
        # 1) reduce, if a rule matches the top of the stack
        cands = []
        for lhs, rhs in phrase:
            n = len(rhs)
            if n <= len(stack) and [t.label() for t in stack[-n:]] == rhs:
                cands.append((n, lhs, rhs))
        cands.sort(key=lambda c: -c[0])
        if cands:
            n, lhs, rhs = cands[0]
            blocked = False
            if mode == "lookahead" and buf:
                nxt = lex[buf[0]][0]
                for lhs2, rhs2 in phrase:
                    if len(rhs2) > n and rhs2[:n] == rhs and nxt in first.get(rhs2[n], set()):
                        blocked = True
                        why = f"lookahead: next word '{buf[0]}' is {nxt}, which can continue {lhs2} → {' '.join(rhs2)}"
                        break
            if not blocked:
                kids = stack[-n:]
                del stack[-n:]
                stack.append(Tree(lhs, kids))
                snapshot("REDUCE", f"{lhs} → {' '.join(rhs)}")
                done = True
        # 2) otherwise shift the next word with its first category
        if not done and buf:
            w = buf.pop(0)
            cat = lex[w][0]
            stack.append(Tree(cat, [w]))
            extra = f" (other categories ignored: {', '.join(lex[w][1:])})" if len(lex[w]) > 1 else ""
            snapshot("SHIFT", f"'{w}' as {cat}{extra}" + (f" — {why}" if cands and mode == "lookahead" else ""))
            done = True
        if not done:
            break
    ok = len(stack) == 1 and stack[0].label() == "S" and not buf
    if not ok:
        snapshot("STUCK", "No rule matches the stack and the buffer is empty." if not buf else "No move possible.")
    return {"steps": steps, "ok": ok, "missing": [], "tree": stack[0] if ok else None, "stack": stack}


def sr_view(res: dict, k: int) -> str:
    if res.get("missing"):
        return note(f"Words not in the grammar: <b>{esc(', '.join(res['missing']))}</b>", "bad")
    steps = res["steps"]
    if not steps:
        return ""
    k = max(0, min(k, len(steps) - 1))
    s = steps[k]
    box = lambda items, new: "".join(f'<span class="cell{" new" if new and i == len(items) - 1 else ""}">{esc(x)}</span>'
                                     for i, x in enumerate(items)) or '<span style="color:#94a3b8">(empty)</span>'
    colour = {"SHIFT": "#1d4ed8", "REDUCE": "#15803d", "STUCK": "#b91c1c", "start": "#475569"}[s["action"]]
    out = (f"<div style='display:grid;grid-template-columns:110px 1fr;gap:8px;align-items:center;font-size:17px'>"
           f"<b>Stack</b><div class='stack-box'>{box(s['stack'], s['action'] in ('SHIFT', 'REDUCE'))}</div>"
           f"<b>Buffer</b><div class='stack-box'>{box(s['buffer'], False)}</div>"
           f"<b>Action</b><div><span style='color:{colour};font-weight:700'>{esc(s['action'])}</span> &nbsp; {esc(s['detail'])}</div></div>"
           f"<p style='color:#64748b'>Step {k} of {len(steps) - 1}</p>")
    if k == len(steps) - 1:
        out += note("✅ Parsed: the stack holds a single S." if res["ok"] else
                    "❌ The parser is stuck. A deterministic parser never goes back, so an early wrong choice "
                    "(a reduce, or a word's category) cannot be undone.", "ok" if res["ok"] else "bad")
        if res["ok"]:
            out += tree_svg(res["tree"])
    return out


def sr_table(res: dict) -> str:
    return table_html(["step", "stack", "buffer", "action", "detail"],
                      [[i, " ".join(s["stack"]), " ".join(s["buffer"]), s["action"], s["detail"]] for i, s in enumerate(res["steps"])])


# ----------------------------------------------------------------------------------------------- preferences
def _pp_attachment(t: Tree) -> tuple[str, int]:
    """(label of the phrase the first PP attaches to, depth of that attachment)."""
    for pos in t.treepositions():
        node = t[pos]
        if isinstance(node, Tree) and node.label() == "PP":
            parent = t[pos[:-1]]
            return parent.label(), len(pos) - 1
    return "-", 0


def attachment_preferences(sentence: str, grammar_text: str = ATTACH_GRAMMAR) -> dict:
    """All parses, plus the one chosen by minimal attachment (fewest nodes) and by right association (lowest attachment)."""
    g = CFG.fromstring(grammar_text)
    words = [w.strip("?.!,") for w in sentence.split()]
    trees = list(ChartParser(g).parse(words))
    info = []
    for t in trees:
        site, depth = _pp_attachment(t)
        info.append({"tree": t, "nodes": sum(1 for _ in t.subtrees()), "site": site, "depth": depth})
    if not info:
        return {"parses": [], "ma": None, "ra": None}
    ma = min(range(len(info)), key=lambda i: info[i]["nodes"])
    ra = max(range(len(info)), key=lambda i: info[i]["depth"])
    return {"parses": info, "ma": ma, "ra": ra}


# ----------------------------------------------------------------------------------------------- gaps
def gap_view(question: str) -> str:
    g = locate_gap(question)
    if not g:
        return note("No filler–gap found. The analyser handles questions of the form <i>wh-word + auxiliary + subject + verb …</i> "
                    "(e.g. <i>What did Ravi submit?</i>).", "warn")
    toks = [w for w in nltk.word_tokenize(question) if w not in "?.!"]
    out = []
    for i, w in enumerate(toks):
        if i == 0:
            out.append(f"<span class='cell new'>{esc(w)}</span>")
        else:
            out.append(f"<span class='cell'>{esc(w)}</span>")
        if i == g["gap_index"] - 1:
            out.append(f"<span class='cell' style='background:#dcfce7;border-color:#15803d'>___ ← {esc(g['filler'])}</span>")
    base = toks[2:g["gap_index"]] + [f"[{g['filler']}]"] + toks[g["gap_index"]:]
    return (f"<div class='stack-box'>{''.join(out)}</div>"
            + note(f"The wh-word <b>{esc(g['filler'])}</b> was <b>moved</b> to the front. The hold mechanism stores it, and it "
                   f"is put back as the <b>{esc(g['role'])}</b> right after <b>{esc(g['after'])}</b>. "
                   f"Undoing the movement gives the underlying order: <i>{esc(' '.join(base))}</i> — the answer fills the gap.", "info"))


def build_tab():
    import gradio as gr
    gr.HTML(concept_box("Shift-Reduce Simulator — deterministic parsing and human preferences", "Unit III", "Weeks 7–9",
                        "A <b>shift-reduce parser</b> reads words left to right. <b>SHIFT</b> moves the next word onto a stack; "
                        "<b>REDUCE</b> replaces the top items with a phrase when a grammar rule matches. A <b>deterministic</b> parser "
                        "never backtracks, so it needs good choices: a one-word <b>lookahead</b> helps, but <b>garden-path</b> "
                        "sentences still trap it — just as they trap people. When several trees are possible, people prefer "
                        "<b>minimal attachment</b> (fewest nodes) or <b>right association</b> (attach to the nearest phrase)."))
    with gr.Row():
        with gr.Column(scale=2):
            sent = gr.Textbox(label="Sentence", value="the man saw the dog")
            mode = gr.Radio(["greedy", "lookahead"], value="greedy", label="Parser")
            gr.Examples(SR_SAMPLES, inputs=[sent, mode], label="Sample runs (try them in order)")
        with gr.Column(scale=2):
            grammar = gr.Textbox(label="Grammar", value=SR_GRAMMAR, lines=11, elem_classes="mono")
    with gr.Row():
        run_b = gr.Button("Load sentence ▶", variant="primary")
        back_b, next_b, play_b = gr.Button("◀ Back"), gr.Button("Next step ▶"), gr.Button("Auto-play ⏵")
    step = gr.Slider(0, 1, value=0, step=1, label="Step")
    view = gr.HTML()
    show = gr.Checkbox(label="Show steps (full action table)", value=False)
    with gr.Group(visible=False) as steps_box:
        table = gr.HTML()
    gr.Markdown("### Attachment preferences: which tree do people choose?")
    with gr.Row():
        asent = gr.Dropdown(ATTACH_SAMPLES, value=ATTACH_SAMPLES[0], allow_custom_value=True, label="Ambiguous sentence")
        abtn = gr.Button("Compare preferences ▶", variant="primary")
    aout = gr.HTML()
    gr.Markdown("### Movement and gap threading (wh-questions)")
    with gr.Row():
        q = gr.Dropdown(GAP_SAMPLES, value=GAP_SAMPLES[0], allow_custom_value=True, label="Wh-question")
        gbtn = gr.Button("Find the gap ▶", variant="primary")
    gout = gr.HTML()
    gr.Markdown(try_this([
        "Run <i>the man saw the dog</i> with the greedy parser. At which step does it go wrong, and which rule caused it?",
        "Now run it with lookahead. Which word did the parser peek at to avoid the mistake?",
        "Run <i>the horse raced past the barn fell</i>. Why does the lookahead parser still fail? Change one word so that it succeeds.",
        "In the attachment panel, which preference gives the meaning <i>the man had the telescope</i>?"]))
    state = gr.State({"steps": []})

    def load(s, m, g):
        try:
            res = shift_reduce(g, s, m)
        except ValueError as e:
            return {"steps": []}, gr.update(maximum=1, value=0), note(f"Grammar error: {esc(e)}", "bad"), ""
        n = max(len(res["steps"]) - 1, 1)
        return res, gr.update(maximum=n, value=0), sr_view(res, 0), sr_table(res)

    def move(k, res, d):
        k = max(0, min(len(res["steps"]) - 1, int(k) + d))
        return k, sr_view(res, k)

    def play(res):
        for k in range(len(res["steps"])):
            yield k, sr_view(res, k)
            time.sleep(0.8)

    def attach(s):
        r = attachment_preferences(s)
        if not r["parses"]:
            return note("This sentence does not parse with the attachment grammar. Use a sample or words from it.", "bad")
        if len(r["parses"]) == 1:
            return note("Only one tree: nothing to choose.", "info") + tree_svg(r["parses"][0]["tree"], {"PP"})
        cards = ""
        for i, p in enumerate(r["parses"]):
            tags = []
            if i == r["ma"]:
                tags.append("⭐ Minimal attachment (fewest nodes)")
            if i == r["ra"]:
                tags.append("⭐ Right association (nearest phrase)")
            meaning = "PP describes the verb's action" if p["site"] == "VP" else "PP describes the noun just before it"
            cards += (f"<div class='tree-card'><div class='tree-cap'>Parse {i + 1}: PP attached to {p['site']} · "
                      f"{p['nodes']} nodes</div><div>{esc(meaning)}</div><div style='color:#b45309;font-weight:700'>"
                      f"{'<br>'.join(tags) or '&nbsp;'}</div>{tree_svg(p['tree'], {'PP'})}</div>")
        return f"<div class='tree-gallery'>{cards}</div>" + note(
            "The two principles disagree here. Psycholinguistic experiments show readers usually start with minimal attachment "
            "and repair it when the meaning does not fit.", "info")

    run_b.click(load, [sent, mode, grammar], [state, step, view, table])
    sent.submit(load, [sent, mode, grammar], [state, step, view, table])
    next_b.click(lambda k, r: move(k, r, 1), [step, state], [step, view])
    back_b.click(lambda k, r: move(k, r, -1), [step, state], [step, view])
    step.release(lambda k, r: sr_view(r, int(k)), [step, state], view)
    play_b.click(play, state, [step, view])
    show.change(lambda v: gr.update(visible=v), show, steps_box)
    abtn.click(attach, asent, aout)
    gbtn.click(gap_view, q, gout)
    return {"load": (load, [sent, mode, grammar], [state, step, view, table])}
