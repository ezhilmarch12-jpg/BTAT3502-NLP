# BhashaSetu Studio: Student Mini-Project Brief

**BTAT3502 Natural Language Processing · team size 2–3 · duration 3 weeks**

Each project **extends BhashaSetu Studio** with a new feature that teaches or uses an NLP idea on screen.

**How to start:**
1. Fork the repository: https://github.com/ezhilmarch12-jpg/BTAT3502-NLP
2. Open `notebooks/BhashaSetu_Studio.ipynb` in Colab.
3. Read `studio/README.md`, section "How students extend it".

**Rules for every project:**
- Put your logic in **pure functions** and your screen in `build_tab()`, the same pattern as the existing tabs.
- Add **at least three tests** to `tests/`. All tests must pass: `python -m pytest tests -q`.
- Your tab must have a **Concept** panel, **sample inputs**, a **Show steps** switch and a **Try this** box.
- Report results honestly. If your method fails on some inputs, show those inputs in the app and explain why.

---

## Project 1: Hindi past tense and a new language pair (Unit V)
**Objective:** make the rule-based translator handle the Hindi past tense, then add a third language pair (Tamil, Kannada or Marathi).

**Tasks:**
1. Implement the Hindi perfective form, including **ergative ने** with transitive verbs, and verb agreement with the **object's** gender: *रवि ने किताब पढ़ी*. Remove the "not implemented" warning.
2. Create `dict_en_<lang>.json` with at least 60 entries, plus a 30-sentence parallel `.tsv` file, so that IBM Model 1 can align the new language.
3. Add the new directions to the **Direction** list, with five samples and human reference translations.
4. Compare BLEU for the rules and for NLLB-200 on 20 test sentences, and show the results as a table in the tab.

**Expected screen:** the Translator tab with *English → Tamil* in the direction list, Anusaraka layers in the new script, and a BLEU comparison table.

## Project 2: POS-tagger tab — HMM vs perceptron (Units I–II)
**Objective:** a new tab that trains two POS taggers and shows how each one decides.

**Tasks:**
1. Train a bigram **HMM tagger** and NLTK's averaged perceptron on the NLTK Telugu corpus or the Brown news category.
2. For a typed sentence, draw the **Viterbi trellis**: candidate tags per word, with the best path highlighted.
3. Show a **confusion matrix** heat-map on held-out data, using `heatmap_html` from `common.py`.
4. Add a "words never seen in training" panel that reports accuracy on known vs unknown words.

**Expected screen:**
- left: sentence input and tag chips from each tagger
- centre: the Viterbi trellis
- right: an accuracy table and the confusion matrix

## Project 3: Sentiment classifier on Studio data vs real feedback (Units IV–V)
**Objective:** train a classifier on synthetic data from the Datasets tab and measure how well it works on **real** student feedback.

**Tasks:**
1. Generate 300 English and 150 Telugu sentiment rows in the Datasets tab.
2. Train **Naive Bayes** and **logistic regression** classifiers with TF-IDF features.
3. Collect 60 real, anonymised feedback sentences from your class and label them by hand, with two annotators. Report their **agreement (Cohen's κ)**.
4. Show the following in a new tab:
   - prediction with the top weighted words for each class
   - accuracy on synthetic vs real data
   - the sentences with negation that the model gets wrong

**Expected screen:** a text box, a predicted label with a probability bar, a word-weight chart and an evaluation table.

## Project 4: Question-answering tab over university notices (Units III–V)
**Objective:** answer Telugu or English questions by combining the CLIR search, the gap finder and the logical-form module.

**Tasks:**
1. Extend the knowledge base with 30 facts from real (public) university notices, and keep the "SAMPLE" label for any invented ones.
2. Pipeline:
   1. detect the language
   2. find the question type and the gap
   3. build the logical form
   4. if no fact matches, search the notices (CLIR) and return the best sentence, using the Summariser's Luhn scores
3. Show every step: language → wh-word / gap → logical form → KB hit or search results → answer.
4. Evaluate on 40 questions, 20 in each language, and report the accuracy of each step.

**Expected screen:** a chat-style question box, an expandable "how I found this" panel showing each step, and an evaluation table.

## Project 5: Tiny transformer vs n-gram (Unit IV)
**Objective:** train a **very small character-level transformer** (2 layers, about 100 k parameters, PyTorch, a few minutes on the Colab CPU) on the university query corpus, and compare it with the n-gram model in the Mini-LLM tab.

**Tasks:**
1. Implement or adapt a minimal decoder-only transformer, and document every block in the Concept panel.
2. Plot training loss per epoch, and compare its **perplexity** with the 1–4-gram Kneser-Ney models on the same held-out split.
3. Show an **attention heat-map** for a generated sentence: which earlier characters each new character looked at.
4. Generate 20 sentences from each model and count novel vs copied sentences and grammatical ones (judged by hand).

**Expected screen:** a model picker (n-gram / transformer), generated text, a loss curve, a perplexity table and an attention heat-map.

---

## Assessment rubric (50 marks)

| Criterion | Excellent (9–10) | Good (6–8) | Needs work (0–5) |
|---|---|---|---|
| **Innovation** | Goes beyond the brief with a clear new idea, for example a new language or a clever visualisation | Completes the brief with some own choices | Copies existing tabs with little change |
| **Implementation** | Pure functions, at least 3 meaningful tests passing, no crashes, honest handling of bad input | Works for the samples; a few tests | Crashes or has no tests |
| **UI clarity** | Concept panel, samples, Show steps and Try this all present; a student understands the screen without help | Most elements present; some clutter | Hard to follow; missing elements |
| **Explanation** | Report and Concept text are accurate, plain-language and match the real outputs; failures are shown and explained | Mostly accurate; failures mentioned | Claims not supported by the outputs |
| **Viva** | Every member explains the algorithm, the code path and one failure case | Explains the main idea; struggles with details | Cannot explain their own code |

**Deliverables:**
- a GitHub pull request or fork link
- a 5-minute live demo using the Colab link
- a 4-page report (problem, method, screenshots, evaluation, limitations)
- a contribution statement for each team member
