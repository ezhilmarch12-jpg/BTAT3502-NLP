"""BhashaSetu — the semester product: a Telugu–English question answering and search assistant (Week 14).

Run in Colab:  from bhashasetu.app import build_ui; build_ui().launch(share=True)
"""
from bhashasetu.clir.collection import DOCS
from bhashasetu.clir.engine import BilingualSearch
from bhashasetu.lm.spell import QuerySpeller
from bhashasetu.mt.anusaraka import gloss
from bhashasetu.parser.understand import understand
from bhashasetu.pipeline.langid import LangID
from bhashasetu.pipeline.normalize import detect_script
from bhashasetu.semantics.kb import answer
from bhashasetu.summarizer.extractive import summarize

_SEARCH, _SPELL, _LID = BilingualSearch(DOCS), QuerySpeller(), LangID()


def respond(question: str) -> dict:
    """Run every BhashaSetu component on one question and return the pieces for the UI."""
    q = question.strip()
    corrected = _SPELL.correct(q) if detect_script(q) == "en" else q
    hits = _SEARCH.search(corrected, k=3)
    return {
        "language": _LID.predict(q),
        "corrected": corrected if corrected != q.lower() else None,
        "understanding": {k: v for k, v in understand(corrected).items() if k != "tree"},
        "answer": answer(corrected)["answer"],
        "results": hits,
        "summary": next((summarize(t, k=1) for _, _, t in hits if detect_script(t) == "en"), ""),
        "gloss for staff": gloss(q)["reading"] if detect_script(q) == "te" else None,
    }


def build_ui():
    import gradio as gr

    def ui(q):
        r = respond(q)
        res = "\n".join(f"{d} ({s}): {t}" for d, s, t in r["results"]) or "No matching notice."
        meta = f"Language: {r['language']}" + (f"  ·  Did you mean: {r['corrected']}" if r["corrected"] else "")
        if r["gloss for staff"]:
            meta += f"\nGloss for staff: {r['gloss for staff']}"
        return r["answer"], res, r["summary"], meta

    return gr.Interface(fn=ui, inputs=gr.Textbox(label="Ask in Telugu or English", placeholder="హాస్టల్ ఫీజు ఎంత? / When is the semester exam?"),
                        outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Matching notices"), gr.Textbox(label="Summary"), gr.Textbox(label="Details")],
                        title="BhashaSetu — భాషాసేతు", description="BTAT3502 NLP semester product · The Apollo University (sample data)")


if __name__ == "__main__":
    build_ui().launch(share=True)
