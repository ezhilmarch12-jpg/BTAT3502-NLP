"""BhashaSetu Studio — an interactive GUI that teaches the BTAT3502 NLP syllabus, one tab per topic.

Run locally (from the repository folder):   python studio/app.py
Run in Google Colab:                        see notebooks/BhashaSetu_Studio.ipynb  (it calls launch(share=True))
"""
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from studio.common import CSS, HEAD, setup_nltk  # noqa: E402

setup_nltk()

import gradio as gr  # noqa: E402

from studio.tabs import (clir_search, dataset_generator, meaning, morphology, parse_tree, shift_reduce,  # noqa: E402
                         summariser, text_explorer, text_generator, translator)

TABS = [  # (tab title, module)
    ("1 · Explorer", text_explorer),
    ("2 · Parse Trees", parse_tree),
    ("3 · Morphology", morphology),
    ("4 · Shift-Reduce", shift_reduce),
    ("5 · Meaning", meaning),
    ("6 · Mini-LLM", text_generator),
    ("7 · Translator", translator),
    ("8 · Summariser", summariser),
    ("9 · CLIR Search", clir_search),
    ("10 · Datasets", dataset_generator),
]

HEADER = """
<div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:8px;padding:4px 2px 8px;border-bottom:3px solid #0e7490">
  <div>
    <div style="font-size:30px;font-weight:800;color:#0f172a">BhashaSetu Studio <span style="color:#0e7490">· భాషాసేతు</span></div>
    <div style="font-size:16px;color:#334155">See how NLP works, step by step — BTAT3502 Natural Language Processing, B.Tech CSE (AI &amp; DS), VI semester</div>
  </div>
  <div style="font-size:14px;color:#475569;text-align:right">The Apollo University · Dr. E. Ezhilarasan<br>
    <a href="https://github.com/ezhilmarch12-jpg/BTAT3502-NLP" target="_blank">github.com/ezhilmarch12-jpg/BTAT3502-NLP</a></div>
</div>
"""


def build_app():
    """Build the Gradio Blocks app with one tab per syllabus feature."""
    kwargs = {"title": "BhashaSetu Studio — BTAT3502 NLP"}
    style = {"theme": gr.themes.Soft(primary_hue="cyan", text_size="lg"), "css": CSS, "head": HEAD}
    in_blocks = "css" in inspect.signature(gr.Blocks.__init__).parameters      # Gradio 4/5 take style in Blocks()
    if in_blocks:
        kwargs.update(style)
    with gr.Blocks(**kwargs) as demo:
        gr.HTML(HEADER)
        loaders = []
        with gr.Tabs():
            for title, module in TABS:
                with gr.Tab(title):
                    hooks = module.build_tab() or {}
                    if "load" in hooks:
                        loaders.append(hooks["load"])
        gr.Markdown("<center style='color:#64748b'>Sample data only (notices, facts and dictionaries are for teaching). "
                    "Code: MIT · Teaching material: CC BY-NC-SA 4.0</center>")
        for fn, inputs, outputs in loaders:          # every tab opens with its first sample already worked out
            demo.load(fn, inputs, outputs)
    demo._studio_style = {} if in_blocks else style
    return demo


def launch(share: bool = False, **kw):
    demo = build_app()
    style = getattr(demo, "_studio_style", {})
    params = inspect.signature(demo.launch).parameters
    demo.launch(share=share, **{k: v for k, v in style.items() if k in params}, **kw)
    return demo


if __name__ == "__main__":
    launch(share="--share" in sys.argv)
