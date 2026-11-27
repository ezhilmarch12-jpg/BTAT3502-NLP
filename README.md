# BTAT3502 Natural Language Processing — Course Materials

Practical, code-first teaching materials for **BTAT3502 Natural Language Processing** (L-T-P-C 3-0-0-3),
B.Tech CSE (AI & Data Science), VI semester, **The Apollo University**.

Every week has a slide deck, a PDF lab handout and a Google Colab notebook. Across the semester, student teams build
**BhashaSetu**, a Telugu–English assistant for cross-lingual question answering and summarization, one Product Increment (PI) per unit.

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
| 2 | Unit I | Levels of language analysis, representations, organization of NLU systems | coming soon |
| 3 | Unit I / II | Outline of English syntax; grammars and parsing intro (PI-1 due) | coming soon |
| 4 | Unit II | Top-down and bottom-up parsers, transition network grammars | coming soon |
| 5 | Unit II | Feature systems, augmented grammars, morphology and the lexicon | coming soon |
| 6 | Unit II / III | ATNs, Bayes rule, Shannon game, entropy and cross entropy (PI-2 due) | coming soon |
| 7 | Unit III | Movement phenomenon, handling questions in CFGs | coming soon |
| 8 | Unit III | Hold mechanisms in ATNs, gap threading | coming soon |
| 9 | Unit III / IV | Parsing preferences, shift-reduce and deterministic parsers; logical form (PI-3 due) | coming soon |
| 10 | Unit IV | Word senses, logical form, thematic roles, speech acts, model theory | coming soon |
| 11 | Unit IV | n-gram language models, evaluation, adaptation, multilingual LMs (PI-4 due) | coming soon |
| 12 | Unit V | Machine translation survey | coming soon |
| 13 | Unit V | Anusaraka and automatic summarization | coming soon |
| 14 | Unit V | Multilingual IR, CLIR, IR evaluation; demo day (PI-5 due) | coming soon |

Each `weekNN/` folder holds the notebook (`.ipynb`), the slides (`.pptx` and `.pdf`) and the lab handout (`.pdf`).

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
python -m pytest tests/        # checks the BhashaSetu modules
```

## Repository layout

```
BTAT3502-NLP/
├── README.md
├── week01 … week14/        slides (.pptx + .pdf), lab handout (.pdf), Colab notebook
├── mini-projects/unit1 … unit5/   starter code + task README for each unit's mini project
├── bhashasetu/             semester product: pipeline/ parser/ semantics/ lm/ mt/ clir/ summarizer/
├── tests/                  pytest checks for bhashasetu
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

## Keys and secrets

Never commit passwords, API keys or tokens. When a notebook needs a key (for example a Hugging Face token),
add it in Colab's **Secrets** panel (key icon, left sidebar) and read it with `google.colab.userdata.get("HF_TOKEN")`.

## Licence

Teaching material (slides, handouts, notebook text): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Source code (`bhashasetu/`, `tests/`, `tools/`, code cells): MIT — see `LICENSE`.

## Textbooks

James Allen, *Natural Language Understanding*, 2nd ed. · Bikel & Zitouni, *Multilingual Natural Language Processing Applications* ·
Bharati, Chaitanya & Sangal, *Natural Language Processing: A Paninian Perspective*.
