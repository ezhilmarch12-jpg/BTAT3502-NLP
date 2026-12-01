# BhashaSetu Studio · భాషాసేతు

**See how NLP works, step by step.** BhashaSetu Studio is an interactive app for **BTAT3502 Natural Language Processing** (B.Tech CSE (AI & DS), VI semester, The Apollo University). It has one tab for each syllabus topic. In each tab students type input, press a button and watch the algorithm's internal steps: the parse chart filling, the shift-reduce stack, the next-word probabilities, the translation layers. They see the working, not just the answer.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/notebooks/BhashaSetu_Studio.ipynb)

Instructor: Dr. E. Ezhilarasan · Repository: https://github.com/ezhilmarch12-jpg/BTAT3502-NLP

---

## Features

| Tab | What students see | Syllabus | Week |
|---|---|---|---|
| **1 · Explorer** | Text → sentences → tokens → POS chips → lemmas → named entities → speech acts → pronoun links, shown level by level (English and Telugu) | Unit I: levels of analysis, English syntax | 1–3 |
| **2 · Parse Trees** | Any CFG plus a sentence → every parse tree drawn; the CYK chart fills step by step (Next / Auto-play); ambiguity growth chart | Unit II: CFGs, chart parsing | 3–4 |
| **3 · Morphology** | Word → stem + affixes (English and Telugu); feature structure as an attribute–value matrix; unification succeeds or fails with the clash shown; agreement checker | Unit II: morphology, features, augmented grammars | 5–6 |
| **4 · Shift-Reduce** | Stack / buffer / action animation; greedy vs one-word lookahead; garden-path failure; minimal attachment vs right association; filler–gap finder for wh-questions | Unit III: movement, hold mechanism, gap threading, deterministic parsing, preferences | 7–9 |
| **5 · Meaning** | Sentence → thematic roles (active and passive) → event logical form; questions → λ-logical form answered from a knowledge base; Lesk and extended Lesk with overlap scores for every sense | Unit IV: semantic interpretation, logical form, WSD | 9–10 |
| **6 · Mini-LLM** | Train a 1–4-gram model on a corpus or your own .txt file; generate with temperature and top-k; next-word probability bars per step; MLE / add-one / Kneser-Ney perplexity table; distilgpt2 for comparison | Unit IV: language models, smoothing, perplexity | 11 |
| **7 · Translator** | English ↔ Telugu / Hindi: (a) dictionary + reordering rules (rules listed), (b) IBM Model 1 alignment heat-map, (c) NLLB-200 neural MT; Anusaraka-style three layers; BLEU against a reference | Unit V: MT survey, Anusaraka | 12–13 |
| **8 · Summariser** | Lead-k, Luhn or TextRank; chosen sentences highlighted; score bar chart; TextRank similarity graph; ROUGE-1/2 comparison of all three | Unit V: summarization | 13 |
| **9 · CLIR Search** | Telugu or English query → word-by-word translation → BM25 term weights → per-language rankings → merged results; evaluation with translation ON vs OFF | Unit V: cross-lingual IR | 14 |
| **10 · Datasets** | Synthetic labelled data: sentiment (English and Telugu), NER with BIO tags, parallel pairs (English–Telugu / Hindi), QA pairs, LM-generated queries; label chart; CSV/JSON download | Weeks 11–14, for mini-projects | 11–14 |

Every tab has:

- a **Concept** panel in plain English, with the unit and week
- **one-click samples**
- a **Show steps** switch that shows the intermediate data structures
- a **🎯 Try this** challenge for students

## Screenshots

| | |
|---|---|
| ![Explorer](../docs/studio_screenshots/tab01.png) | ![Parse Trees](../docs/studio_screenshots/tab02.png) |
| ![Morphology](../docs/studio_screenshots/tab03.png) | ![Shift-Reduce](../docs/studio_screenshots/tab04.png) |
| ![Meaning](../docs/studio_screenshots/tab05.png) | ![Mini-LLM](../docs/studio_screenshots/tab06.png) |
| ![Translator](../docs/studio_screenshots/tab07.png) | ![Summariser](../docs/studio_screenshots/tab08.png) |
| ![CLIR](../docs/studio_screenshots/tab09.png) | ![Datasets](../docs/studio_screenshots/tab10.png) |

## How to run

### In Google Colab (recommended for class)
1. Click the **Open in Colab** badge above.
2. Choose **Runtime → Run all**.
3. After about two minutes a link like `https://xxxx.gradio.live` appears under the last cell. Open it, and share it with students. The link works for 72 hours while the notebook runs.

### On your own computer
```bash
git clone https://github.com/ezhilmarch12-jpg/BTAT3502-NLP.git
cd BTAT3502-NLP
pip install -r requirements.txt
python studio/app.py              # opens on http://127.0.0.1:7860
python studio/app.py --share      # also creates a public link
```

The first start downloads the NLTK data it needs (about 30 MB).

### The neural panels are optional
Two panels use large pretrained models:

- **distilgpt2** in tab 6 (about 350 MB)
- **NLLB-200 distilled 600M** in tab 7 (about 2.5 GB)

They download only when you click their button, and they need the `transformers` package, which is already installed in Colab. Everything else runs offline on a normal laptop, with no API keys and no paid services.

### Tests
```bash
python -m pytest tests -q        # 22 tests: every tab's logic plus the BhashaSetu package
```

## How it is built

```
studio/
  app.py                 builds the Gradio app: header + 10 tabs; each tab loads its first sample on start-up
  common.py              shared helpers: NLTK set-up, Concept panel, chips, tables, heat-maps, SVG trees, Plotly bars, CSS
  tabs/
    text_explorer.py     analyze(text)                          → render()
    parse_tree.py        all_parses(), cyk_steps(), ambiguity_growth()
    morphology.py        analyse_word(), unify()
    shift_reduce.py      shift_reduce(), attachment_preferences(), gap_view()
    meaning.py           thematic_roles(), lesk()
    text_generator.py    train(), generate(), perplexity_table()
    translator.py        en_to_x(), x_to_en(), alignment(), bleu(), neural_translate()
    summariser.py        sentence_scores(), summarise()
    clir_search.py       search_steps(), evaluate()
    dataset_generator.py make_dataset()
  assets/                dict_en_te.json, dict_en_hi.json, english_verbs.json, parallel_hi_en.tsv, sample_articles.json
notebooks/BhashaSetu_Studio.ipynb   Colab launcher
tests/test_studio.py                tests for the studio
```

Each tab file has **pure logic functions**, which take text and return Python data, and one `build_tab()` function that draws the screen. You can test the logic without a GUI: `from studio.tabs.translator import translate; translate("where is the library", "English → Telugu")`.

The studio **reuses the semester product package `bhashasetu/`** instead of re-implementing it:

| Tab | Package modules used |
|---|---|
| 1 · Explorer | the tagger, NER, chunker and speech-act rules |
| 2 · Parse Trees | the query grammar |
| 3 · Morphology | the Telugu morphological analyser and the agreement grammar |
| 4 · Shift-Reduce | the gap locator |
| 5 · Meaning | the knowledge-base logical forms |
| 6 · Mini-LLM | the Kneser-Ney n-gram model |
| 7 · Translator | the Anusaraka dictionary and IBM Model 1 |
| 8 · Summariser | the summariser and ROUGE |
| 9 · CLIR Search | the BM25 bilingual search |

A test checks that the Summariser tab chooses exactly the same sentences as the package.

## How students extend it

| Goal | What to do |
|---|---|
| Add words to the translator | Edit `studio/assets/dict_en_te.json` or `dict_en_hi.json`; verbs need a stem and a tense marker. Then run the tests. |
| Add a sample | Append to the `SAMPLES` list at the top of the tab's file. |
| Add a tab | Copy any file in `studio/tabs/`, keep the `build_tab()` pattern, add the module to `TABS` in `app.py`, and write a test. |
| Add a language | Add `dict_en_<code>.json` plus a parallel `.tsv` file, and extend `DIRECTIONS` in `translator.py`. |

Project ideas with objectives and rubrics are in [`docs/Studio_Project_Brief.md`](../docs/Studio_Project_Brief.md). The instructor's classroom script is in [`docs/Studio_Demo_Script.md`](../docs/Studio_Demo_Script.md).

## Honest limits (good discussion points)

- The dictionaries, notices and facts are **small sample data** for teaching.
- The rule-based translator handles simple sentences and does not do Hindi past tense yet. Unknown words are shown in [brackets].
- Lesk is often wrong; the tab shows when and why.
- The Telugu POS tagger is trained on NLTK's small Telugu corpus, so many unseen words get the default tag NN.
- The pronoun linking in tab 1 is a recency heuristic, not real coreference resolution.

---
Code: MIT · Teaching material: CC BY-NC-SA 4.0 · © 2026 Dr. E. Ezhilarasan, The Apollo University
