"""BhashaSetu Studio — shared helpers used by every tab.

* setup_nltk()        downloads the NLTK data the studio needs (once, quietly)
* concept_box()       the "Concept" panel shown at the top of every tab
* chips(), table_html(), heatmap_html()   small HTML renderers (the browser draws Telugu/Hindi correctly)
* tree_svg()          draws an nltk.Tree as an SVG picture
* bar_chart()         a Plotly bar chart
* clean_text()        Unicode clean-up for Indian scripts (NFC + ZWNJ/ZWJ handling)
"""
import html
import os
import re
import unicodedata

ASSETS = os.path.join(os.path.dirname(__file__), "assets")

NLTK_PACKAGES = ["punkt_tab", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words",
                 "stopwords", "wordnet", "omw-1.4", "gutenberg", "indian"]


def setup_nltk():
    """Download the NLTK resources the studio uses (skips the ones already present)."""
    import nltk
    paths = {"punkt_tab": "tokenizers/punkt_tab", "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
             "maxent_ne_chunker_tab": "chunkers/maxent_ne_chunker_tab"}
    for pkg in NLTK_PACKAGES:
        try:
            nltk.data.find(paths.get(pkg, f"corpora/{pkg}"))
        except LookupError:
            nltk.download(pkg, quiet=True)
    # load the lazy corpus readers now: several tabs start at once, and NLTK's lazy loading is not thread-safe
    from nltk.corpus import gutenberg, indian, stopwords, wordnet, words
    for corpus in (wordnet, stopwords, gutenberg, indian, words):
        corpus.ensure_loaded()
    wordnet.synsets("dog")


def asset(*parts):
    return os.path.join(ASSETS, *parts)


def read_asset(*parts):
    with open(asset(*parts), encoding="utf-8") as f:
        return f.read()


# ----------------------------------------------------------------------------------------------- text
ZWNJ, ZWJ = "‌", "‍"


def script_of(text: str) -> str:
    """'te' (Telugu), 'hi' (Devanagari) or 'en'."""
    if any("ఀ" <= c <= "౿" for c in text):
        return "te"
    if any("ऀ" <= c <= "ॿ" for c in text):
        return "hi"
    return "en"


def clean_text(text: str, keep_zwnj: bool = True) -> str:
    """NFC-normalise, drop stray zero-width joiners, squeeze spaces.

    ZWNJ (U+200C) is meaningful in Telugu (e.g. స్కాలర్‌షిప్ keeps the half-form) so it is kept by default;
    ZWJ and ZWNJ at the start or end of a word carry no meaning and are removed.
    """
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace(ZWJ, "")
    text = re.sub(f"(^|\\s){ZWNJ}+|{ZWNJ}+(?=\\s|$)", r"\1", text)
    if not keep_zwnj:
        text = text.replace(ZWNJ, "")
    return re.sub(r"\s+", " ", text).strip()


def esc(s) -> str:
    return html.escape(str(s))


# ----------------------------------------------------------------------------------------------- panels
def concept_box(title: str, unit: str, week: str, text: str) -> str:
    """HTML for the Concept panel: what the tab teaches, in plain English."""
    return (f'<div class="concept"><div class="concept-tag">{esc(unit)} · {esc(week)}</div>'
            f'<div class="concept-title">{esc(title)}</div><div class="concept-text">{text}</div></div>')


def try_this(items: list[str]) -> str:
    """Markdown for the 'Try this' challenge box."""
    return "### 🎯 Try this\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))


COLOURS = {  # light, readable chip colours
    "NOUN": "#dbeafe", "VERB": "#dcfce7", "ADJ": "#fef3c7", "ADV": "#fce7f3", "PRON": "#ede9fe", "DET": "#e5e7eb",
    "ADP": "#ffedd5", "NUM": "#cffafe", "CONJ": "#f1f5f9", "PRT": "#f1f5f9", ".": "#f3f4f6", "X": "#f3f4f6",
    "PERSON": "#fde68a", "GPE": "#bbf7d0", "ORGANIZATION": "#bfdbfe", "LOCATION": "#a7f3d0", "FACILITY": "#ddd6fe",
    "GSP": "#bbf7d0", "O": "#f3f4f6",
}


def chips(items: list[tuple[str, str]], palette: dict | None = None) -> str:
    """[(text, label)] -> coloured chips with the label under each word."""
    palette = palette or COLOURS
    out = []
    for text, label in items:
        colour = palette.get(label, "#e5e7eb")
        out.append(f'<span class="chip" style="background:{colour}"><span class="chip-w">{esc(text)}</span>'
                   f'<span class="chip-l">{esc(label)}</span></span>')
    return '<div class="chips">' + "".join(out) + "</div>"


def table_html(header: list, rows: list[list], highlight_rows: set | None = None) -> str:
    highlight_rows = highlight_rows or set()
    h = "".join(f"<th>{esc(c)}</th>" for c in header)
    body = "".join(
        f'<tr class="{"hl" if i in highlight_rows else ""}">' + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>"
        for i, r in enumerate(rows))
    return f'<table class="studio-table"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def heatmap_html(rows: list[str], cols: list[str], values: list[list[float]], title: str = "", fmt: str = "{:.2f}") -> str:
    """A table whose cells are shaded by value (0 → white, max → dark teal). Works for any script."""
    hi = max((v for r in values for v in r), default=1) or 1
    head = "<th></th>" + "".join(f"<th>{esc(c)}</th>" for c in cols)
    body = ""
    for name, vals in zip(rows, values):
        cells = ""
        for v in vals:
            a = v / hi
            colour = f"rgba(13,116,144,{0.08 + 0.85 * a:.2f})"
            txt = "#ffffff" if a > 0.55 else "#0f172a"
            cells += f'<td style="background:{colour};color:{txt};text-align:center">{fmt.format(v)}</td>'
        body += f"<tr><th>{esc(name)}</th>{cells}</tr>"
    cap = f"<caption>{esc(title)}</caption>" if title else ""
    return f'<div style="overflow-x:auto;max-width:100%"><table class="studio-table heat">{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def note(text: str, kind: str = "info") -> str:
    return f'<div class="note note-{kind}">{text}</div>'


# ----------------------------------------------------------------------------------------------- trees
def tree_svg(tree, highlight: set | None = None, scale: float = 1.0) -> str:
    """Draw an nltk.Tree as an inline SVG. `highlight` = set of node labels to colour (e.g. {'PP'})."""
    from nltk import Tree
    highlight = highlight or set()
    W, H = 92 * scale, 62 * scale
    nodes, edges = [], []

    def layout(t, depth, x0):
        """Return (x_centre, next_free_x)."""
        if not isinstance(t, Tree):
            x = x0 + W / 2
            nodes.append((x, depth, str(t), "leaf"))
            return x, x0 + W
        xs, cur = [], x0
        for kid in t:
            cx, cur = layout(kid, depth + 1, cur)
            xs.append(cx)
        x = sum(xs) / len(xs) if xs else x0 + W / 2
        label = t.label() if isinstance(t.label(), str) else str(t.label())
        nodes.append((x, depth, label, "hl" if label in highlight else "node"))
        for cx in xs:
            edges.append((x, depth, cx, depth + 1))
        return x, max(cur, x0 + W)

    _, width = layout(tree, 0, 0)
    depth = max(d for _, d, _, _ in nodes)
    height = (depth + 1) * H + 10
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
             f'viewBox="0 0 {width:.0f} {height:.0f}" class="tree">']
    for x1, d1, x2, d2 in edges:
        parts.append(f'<line x1="{x1:.1f}" y1="{d1 * H + 30:.1f}" x2="{x2:.1f}" y2="{d2 * H + 12:.1f}" stroke="#94a3b8" stroke-width="1.5"/>')
    for x, d, label, kind in nodes:
        fill = {"leaf": "#0f766e", "hl": "#b45309", "node": "#1e293b"}[kind]
        weight = "400" if kind == "leaf" else "700"
        if kind != "leaf":
            bw = max(30, 9 * len(label) + 14) * scale
            bg = "#fef3c7" if kind == "hl" else "#f1f5f9"
            parts.append(f'<rect x="{x - bw / 2:.1f}" y="{d * H + 6:.1f}" width="{bw:.1f}" height="{24 * scale:.1f}" rx="6" fill="{bg}"/>')
        parts.append(f'<text x="{x:.1f}" y="{d * H + 23:.1f}" text-anchor="middle" font-size="{15 * scale:.0f}" '
                     f'font-weight="{weight}" fill="{fill}">{esc(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def trees_gallery(trees, captions=None, highlight=None) -> str:
    captions = captions or [f"Parse {i}" for i in range(1, len(trees) + 1)]
    cards = "".join(f'<div class="tree-card"><div class="tree-cap">{esc(c)}</div>{tree_svg(t, highlight)}</div>'
                    for t, c in zip(trees, captions))
    return f'<div class="tree-gallery">{cards}</div>'


# ----------------------------------------------------------------------------------------------- charts
def bar_chart(labels, values, title="", x_title="", y_title="", highlight=None, horizontal=False, height=340):
    """Plotly bar chart; bars whose index is in `highlight` are drawn in the accent colour."""
    import plotly.graph_objects as go
    highlight = set(highlight or [])
    colours = ["#d97706" if i in highlight else "#0d7490" for i in range(len(values))]
    kw = dict(y=labels, x=values, orientation="h") if horizontal else dict(x=labels, y=values)
    fig = go.Figure(go.Bar(marker_color=colours, text=[f"{v:.3g}" for v in values], textposition="outside", **kw))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, height=height, template="plotly_white",
                      margin=dict(l=40, r=20, t=50, b=40), font=dict(size=14, family="Noto Sans, Noto Sans Telugu, Noto Sans Devanagari"))
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return fig


# ----------------------------------------------------------------------------------------------- style
HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;600;700&family=Noto+Sans+Telugu:wght@400;600;700&family=Noto+Sans+Devanagari:wght@400;600;700&display=swap" rel="stylesheet">
<script>
  // always open in the light theme (readable on classroom projectors)
  if (!location.search.includes('__theme')) { const u = new URL(location); u.searchParams.set('__theme', 'light'); location.replace(u); }
</script>
"""

CSS = """
.gradio-container, .gradio-container * { font-family: 'Noto Sans', 'Noto Sans Telugu', 'Noto Sans Devanagari', sans-serif; }
.gradio-container { font-size: 16px; max-width: 1400px !important; }
code, pre, textarea.mono, .mono textarea { font-family: 'Consolas', 'Courier New', monospace !important; }
.concept { background: #ecfeff; border-left: 6px solid #0e7490; border-radius: 10px; padding: 14px 18px; margin-bottom: 6px; }
.concept-tag { font-size: 13px; font-weight: 700; letter-spacing: .06em; color: #0e7490; text-transform: uppercase; }
.concept-title { font-size: 22px; font-weight: 700; color: #0f172a; margin: 2px 0 6px; }
.concept-text { font-size: 16px; color: #1e293b; line-height: 1.55; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; padding: 6px 0; }
.chip { display: inline-flex; flex-direction: column; align-items: center; border-radius: 10px; padding: 6px 10px; min-width: 44px; }
.chip-w { font-size: 18px; font-weight: 600; color: #0f172a; }
.chip-l { font-size: 12px; color: #334155; font-weight: 700; letter-spacing: .03em; }
.studio-table { border-collapse: collapse; margin: 6px 0; font-size: 15px; }
.studio-table th, .studio-table td { border: 1px solid #cbd5e1; padding: 5px 10px; vertical-align: top; }
.studio-table thead th { background: #f1f5f9; }
.studio-table tr.hl td { background: #fef3c7; font-weight: 600; }
.studio-table caption { caption-side: top; font-weight: 700; padding: 4px; text-align: left; }
.heat td { min-width: 56px; }
.note { border-radius: 8px; padding: 10px 14px; margin: 6px 0; font-size: 15px; }
.note-info { background: #eff6ff; border: 1px solid #bfdbfe; }
.note-warn { background: #fffbeb; border: 1px solid #fcd34d; }
.note-ok { background: #f0fdf4; border: 1px solid #86efac; }
.note-bad { background: #fef2f2; border: 1px solid #fca5a5; }
.tree-gallery { display: flex; flex-wrap: wrap; gap: 14px; }
.tree-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 8px; overflow-x: auto; max-width: 100%; background: #fff; }
.tree-cap { font-weight: 700; color: #0e7490; margin-bottom: 4px; }
.level { display: grid; grid-template-columns: 150px 1fr; gap: 10px; border-bottom: 1px solid #e2e8f0; padding: 8px 0; }
.level-name { font-weight: 700; color: #0e7490; }
.hl-sent { background: #fde68a; border-radius: 4px; padding: 1px 2px; }
.dim-sent { color: #64748b; }
.stack-box { display: flex; gap: 6px; flex-wrap: wrap; min-height: 40px; align-items: center; }
.cell { border: 1px solid #94a3b8; border-radius: 6px; padding: 4px 8px; background: #fff; font-weight: 600; }
.cell.new { background: #fde68a; border-color: #d97706; }
.layer { font-size: 18px; padding: 4px 0; }
.big { font-size: 22px; font-weight: 600; }
footer { display: none !important; }
"""
