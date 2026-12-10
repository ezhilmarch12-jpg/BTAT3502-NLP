# BTAT3502 Natural Language Processing — Course Materials

Practical, code-first teaching materials for **BTAT3502 Natural Language Processing** (L-T-P-C 3-0-0-3),
B.Tech CSE (AI & Data Science), VI semester, **The Apollo University**.

Every week has a slide deck, a PDF lab handout and a Google Colab notebook. Across the semester, student teams build
**BhashaSetu**, a Telugu–English assistant for cross-lingual question answering and summarization, one Product Increment (PI) per unit.

## BhashaSetu Studio — the whole syllabus in one interactive app

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/notebooks/BhashaSetu_Studio.ipynb)

A Gradio app with **10 tabs, one per syllabus topic**: text explorer, parse trees and CYK chart, morphology and unification,
shift-reduce parsing and gaps, thematic roles and Lesk, an n-gram mini-LLM, English ↔ Telugu/Hindi translation (rules, IBM Model 1,
neural), summarization, cross-lingual search and a dataset generator. Every tab shows the algorithm's internal steps.
Open the badge, choose **Runtime → Run all**, and share the `gradio.live` link with the class.

![BhashaSetu Studio](docs/studio_screenshots/tab07.png)

Details: [`studio/README.md`](studio/README.md) · Classroom script: [`docs/Studio_Demo_Script.md`](docs/Studio_Demo_Script.md) ·
Mini-projects: [`docs/Studio_Project_Brief.md`](docs/Studio_Project_Brief.md)

## Instructor

| | |
|---|---|
| Name | Dr. E. Ezhilarasan, Assistant Professor |
| Department | CSE (AI & Data Science), School of Technology, The Apollo University, Chittoor, Andhra Pradesh |
| E-mail | ezhilarasan_e@apollouniversity.edu.in |
| ORCID | [0000-0001-5000-4577](https://orcid.org/0000-0001-5000-4577) |

## Weekly materials

| Week | Unit | Topics | Notebook |
|---|---|---|---|
| 1 | Unit I | Study of language, NLP applications, evaluating NLU systems | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week01/W01_Intro_to_NLP.ipynb) |
| 2 | Unit I | Levels of language analysis, representations, organization of NLU systems | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week02/W02_Levels_of_Analysis.ipynb) |
| 3 | Unit I / II | Outline of English syntax; grammars and parsing intro (PI-1 due) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week03/W03_English_Syntax.ipynb) |
| 4 | Unit II | Top-down and bottom-up parsers, transition network grammars | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week04/W04_Parsers_TNG.ipynb) |
| 5 | Unit II | Feature systems, augmented grammars, morphology and the lexicon | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week05/W05_Features_Morphology.ipynb) |
| 6 | Unit II / III | ATNs, Bayes rule, Shannon game, entropy and cross entropy (PI-2 due) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week06/W06_ATN_Entropy.ipynb) |
| 7 | Unit III | Movement phenomenon, handling questions in CFGs | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week07/W07_Movement_Questions.ipynb) |
| 8 | Unit III | Hold mechanisms in ATNs, gap threading | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week08/W08_Hold_Gap_Threading.ipynb) |
| 9 | Unit III / IV | Parsing preferences, shift-reduce and deterministic parsers; logical form (PI-3 due) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week09/W09_ShiftReduce_LogicalForm.ipynb) |
| 10 | Unit IV | Word senses, logical form, thematic roles, speech acts, model theory | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week10/W10_Semantics.ipynb) |
| 11 | Unit IV | n-gram language models, evaluation, adaptation, multilingual LMs (PI-4 due) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week11/W11_Language_Models.ipynb) |
| 12 | Unit V | Machine translation survey | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week12/W12_MT_Survey.ipynb) |
| 13 | Unit V | Anusaraka and automatic summarization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week13/W13_Anusaraka_Summarization.ipynb) |
| 14 | Unit V | Multilingual IR, CLIR, IR evaluation; demo day (PI-5 due) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezhilmarch12-jpg/BTAT3502-NLP/blob/main/week14/W14_CLIR_Demo_Day.ipynb) |

Each `weekNN/` folder holds the notebook (`.ipynb`), the slides (`.pptx` and `.pdf`) and the lab handout (`.pdf`).

## NLP Lab (BTAL3502) — 10 experiments

The lab course has its own folder, [`lab/`](lab/): ten Colab notebooks saved with outputs, a slide deck for each experiment (PPTX + PDF, with *Run in Google Colab* buttons), and the lab manual (PDF + Word).

| No. | Experiment | No. | Experiment |
|---|---|---|---|
| 1 | Word Analysis | 6 | POS Tagging: Hidden Markov Model |
| 2 | Word Generation | 7 | POS Tagging: Viterbi Decoding |
| 3 | Morphology | 8 | Building POS Tagger |
| 4 | N-Grams | 9 | Chunking |
| 5 | N-Gram Smoothing | 10 | Building Chunker |

See [`lab/README.md`](lab/README.md) for the Colab badge of each experiment.

## Run the notebooks

**In Google Colab (recommended):** click the badge, then **File → Save a copy in Drive**, then **Runtime → Run all**.
No GPU is needed unless a notebook says so.

**On your own computer:**

```bash
git clone https://github.com/ezhilmarch12-jpg/BTAT3502-NLP.git
cd BTAT3502-NLP
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
python -m pytest tests/        # end-to-end checks of every BhashaSetu increment
python -c "from bhashasetu.app import build_ui; build_ui().launch()"   # the web app (pip install gradio)
```

## Repository layout

```
BTAT3502-NLP/
├── README.md
├── week01 … week14/        slides (.pptx + .pdf), lab handout (.pdf), Colab notebook
├── lab/                    NLP Lab (BTAL3502): 10 notebooks, slides/, manual/, index.html
├── mini-projects/unit1 … unit5/   starter code + task README for each unit's mini project
├── bhashasetu/             semester product: pipeline/ parser/ semantics/ lm/ mt/ clir/ summarizer/
├── studio/                 BhashaSetu Studio: app.py, tabs/ (one file per tab), assets/ (dictionaries, samples)
├── notebooks/              BhashaSetu_Studio.ipynb — Colab launcher for the studio
├── docs/                   studio demo script, mini-project brief, screenshots
├── tests/                  pytest checks for bhashasetu and the studio
├── datasets/               download scripts only (no large files in git)
├── tools/                  helper scripts for the instructor
└── requirements.txt
```

## Product increments (BhashaSetu)

| Increment | Unit | Adds | Due |
|---|---|---|---|
| PI-1 | I | Normalization, tokenization, POS, NER for English and Telugu | Week 3 |
| PI-2 | II | Morphological analyser, feature-based parser, language ID, entropy report | Week 6 |
| PI-3 | III | Question understanding with gap tracking | Week 9 |
| PI-4 | IV | Logical form, word senses, n-gram LM for spelling correction | Week 11 |
| PI-5 | V | Translation, cross-lingual search, summaries, web UI | Week 14 |

## Sample data

The notices in `bhashasetu/clir/collection.py` and the facts in `bhashasetu/semantics/kb.py` are **sample data written for teaching**
(every fact value starts with `SAMPLE:`). Replace them with real university notices before demo day.

## Keys and secrets

Never commit passwords, API keys or tokens. When a notebook needs a key (for example a Hugging Face token),
add it in Colab's **Secrets** panel (key icon, left sidebar) and read it with `google.colab.userdata.get("HF_TOKEN")`.

## Licence

Teaching material (slides, handouts, notebook text): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Source code (`bhashasetu/`, `tests/`, `tools/`, code cells): MIT — see `LICENSE`.

## Textbooks

James Allen, *Natural Language Understanding*, 2nd ed. · Bikel & Zitouni, *Multilingual Natural Language Processing Applications* ·
Bharati, Chaitanya & Sangal, *Natural Language Processing: A Paninian Perspective*.
