# BhashaSetu Studio: Instructor's Demo Script

**BTAT3502 NLP · about 5 minutes per tab · 50 minutes for all ten, or one tab at the start of each week's lab.**

**Before class:**
1. Open `notebooks/BhashaSetu_Studio.ipynb` in Colab and choose **Runtime → Run all**.
2. Open the `gradio.live` link on the projector and share the link with students.
3. Each tab already shows its first sample when it opens.

Every output quoted below is the app's real output for that sample.

---

## Tab 1 · Explorer (Unit I, Weeks 1–3)
**Input:** the first sample, *Dr. Priya Sharma teaches NLP at The Apollo University in Chittoor. She explains parsing with clear examples. Can you share her lecture notes?*

**Point out:**
- **Word classes (chips):** the colour of each chip is its word class. *teaches* is a VERB and *Apollo* is a NOUN.
- **Levels panel, top to bottom:**
  - **Morphology:** *teaches → teach + es*.
  - **Syntax:** *[NP Dr. Priya Sharma]*.
  - **Semantics:** *Chittoor = GPE*. The tagger also labels **NLP** as an ORGANIZATION, which is wrong.
  - **Pragmatics:** the third sentence is a **request (indirect)**, even though it is grammatically a question.
  - **Discourse:** *She → Priya Sharma*.
- **Then click the Telugu sample** and tick **Show steps**. Unseen words get the default tag **NN**, and *విద్యార్థులు* is analysed as *విద్యార్థు + PL*.

**Ask the class:** *"Can you share her lecture notes?" is a question. Why does the pragmatics level call it a request?*

## Tab 2 · Parse Trees (Unit II, Weeks 3–4)
**Input:** the telescope grammar with *I saw the man with the telescope*.

**Point out:**
- **2 parse trees.** The orange **PP** hangs under the **VP** in one tree (I used the telescope) and under the **NP** in the other (the man had it).
- **CYK chart:** press **◀ Back** to step 0, then **Auto-play**. Short spans fill first. The final step puts **S** in cell (0, 7) because *S → NP VP*.
- **Show steps:** the CNF conversion created a helper symbol, **H1 = NP (part)**.
- **Ambiguity growth:** click the counter. The counts are **1, 2, 4, 8, 16, 32**, because each new PP can attach to the noun before it or to the VP.

**Ask the class:** *Which single rule creates the second tree? Delete it and predict the count.* Deleting `| VP PP` leaves 1 tree.

## Tab 3 · Morphology (Unit II, Weeks 5–6)
**Input:** *unhappiness*, then *studies*, then *చదువుతారు*.

**Point out:**
- *unhappiness = un- + happy + -ness*. Show steps reveals the **y-restoring** spelling repair (*unhappi → unhappy*).
- *studies* gives **two feature readings**: a plural noun, or a 3rd-person singular verb.
- *చదువుతారు* gives *[PER=3, NUM=pl, TENSE=fut_hab]*.
- **Unification:** the second sample pair **fails** with *NUM: sg ≠ pl*.
- **Agreement checker:** *the exam are ready* gives **agreement error**.

**Ask the class:** *Why does the analyser split* business *into* busy + ness*? Is a dictionary check enough?*

## Tab 4 · Shift-Reduce (Unit III, Weeks 7–9)
**Input:** the sample runs, in order.

**Point out:**
- **greedy, *the man saw the dog*:** step through with **Next step**. After *saw* the parser reduces **VP → V** and then **S → NP VP** too early, and gets **stuck**.
- **lookahead, same sentence:** at *saw* it peeks at *the* (Det), which can begin the NP of **VP → V NP**, so it **shifts** instead. The parse succeeds and the tree is drawn.
- **lookahead, *the horse raced past the barn fell*:** *raced* is taken as the main verb, so the parser is stuck at *fell*. This is a **garden path**.
- **Attachment panel:**
  - **Minimal attachment** chooses the VP tree (12 nodes).
  - **Right association** chooses the NP tree (13 nodes).
- **Gap panel:** *What did Ravi submit to the office?* gives the underlying order *Ravi submit [what] to the office*.

**Ask the class:** *Which one change to the garden-path sentence lets the parser succeed?* For example, *the horse that was raced …* or removing *fell*.

## Tab 5 · Meaning (Unit IV, Weeks 9–10)
**Input:** *Ravi wrote the exam in the hall with a blue pen.*, then the passive sample.

**Point out:**
- **Roles:** AGENT *Ravi*, THEME *the exam*, INSTRUMENT *a blue pen*, LOCATION *the hall*.
- **Logical form:** `∃e. write(e) ∧ agent(e, ravi) ∧ theme(e, exam) ∧ instrument(e, pen) ∧ location(e, hall) ∧ past(e)`
- In the passive *The form was submitted by Priya on Monday*, the **subject becomes THEME** and *by Priya* becomes AGENT.
- **Questions:** *When is the semester exam?* gives `\x.time(exam, x)` and the answer from the knowledge base. *పరీక్ష ఎప్పుడు?* gives the **same** logical form.
- **Lesk, first *bank* sample:**
  - **Simple Lesk** scores every sense at 0, so it falls back to sense 1 (sloping land), which is wrong.
  - **Extended Lesk** picks *bank.n.09*, the building, because the word *deposited* is shared.
- **Both *paper* samples fail.**

**Ask the class:** *Ravi ate the rice with Priya. The rule says INSTRUMENT. What should it be, and what extra knowledge would fix it?* The answer is COMITATIVE / accompaniment, and the parser would need to know that Priya is a person.

## Tab 6 · Mini-LLM (Unit IV, Week 11)
**Input:** University queries, n = 2, start words *where is the*, temperature 1.0, top-k 10, seed 7.

**Point out:**
- The output is *where is the **semester results*** followed by **⏹** (the end symbol). Darker words were more probable.
- **Step 1 bars:** *exam* was most likely (0.15), but sampling picked *semester* (0.11). That is what **sampling** means.
- **Emma, n = 1 vs n = 3:** unigram output is word salad (*i the had*). The trigram output is fluent but often copied from the book.
- **Perplexity button** (university corpus):

  | n | MLE | Add-one | Kneser-Ney |
  |---|---|---|---|
  | 2 | ∞ | 24.5 | 9.7 |

- Optionally, show **distilgpt2** to contrast with a real neural language model.

**Ask the class:** *Why is MLE perplexity infinite for every n ≥ 2?*

## Tab 7 · Translator (Unit V, Weeks 12–13)
**Input:** *Ravi reads a book in the library*, English → Telugu.

**Point out:**
- **Output:** *రవి లైబ్రరీలో పుస్తకం చదువుతాడు*, with **BLEU 1.00** against the reference.
- **Rules applied:** R1 (drop articles), R3 / R7 (*in the library → లైబ్రరీలో*), R4 (verb last), R6 (agreement).
- **Change Ravi to Priya:** the verb becomes *చదువుతుంది*, because R6 is gender agreement.
- **Anusaraka layers:**
  - **Layer 1:** word by word in English order.
  - **Layer 2:** reordered, with the endings still separate.
  - **Layer 3:** fluent.
- **IBM Model 1 heat-map:** *పుస్తకం ↔ book* is dark. *రవి* and *చదువుతాడు* are all zeros because they never occur in the 20 training sentences.
- **Then try:**
  - Telugu → English, *రవి లైబ్రరీలో పుస్తకం చదువుతాడు*. The output is *Ravi reads **the** book in the library* and BLEU drops to 0.49, only because of *the* vs *a*.
  - English → Hindi, *Priya writes a letter with a pen*. The output is *प्रिया पेन से पत्र लिखती है*.
- **Neural:** in Colab, click **Load model** to compare with NLLB-200.

**Ask the class:** *BLEU dropped from 1.0 to 0.49 for a meaning-preserving change. What does that tell you about BLEU?*

## Tab 8 · Summariser (Unit V, Week 13)
**Input:** the library notice, k = 2.

**Point out:**
- **Luhn** picks S3 (*Students must show their identity card…*) and S9 (*…keep the library clean and silent*). ROUGE-1 F1 is 0.41.
- **Show steps** lists the most frequent content words.
- **TextRank:** switch method and hover over the graph. Bigger nodes are more central.
- **Compare all three:** on this notice, Lead-2 gets the lowest ROUGE-1 (0.34).
- **Solar-panel article:** Luhn wins (0.50).

**Ask the class:** *Lead-k is unbeatable on news, but weak here. Why?*

## Tab 9 · CLIR Search (Unit V, Week 14)
**Input:** *హాస్టల్ ఫీజు ఎంత*

**Point out:**
- **Translation chips:**
  - *హాస్టల్ → hostel*
  - *ఫీజు → fee*
  - *ఎంత → no content word*: question words do not help search.
- **Results:** Telugu **T2** and English **E3** both score 1.0. E14 (girls' hostel) comes third.
- **Untick "Translate the query":** the English notices vanish.
- **Evaluate:**
  - **Recall@3** goes from **0.48 to 1.00** with translation.
  - **Precision@3** goes from **0.33 to 0.71**.

**Ask the class:** *In* bus fee*, why does* bus *add more to the score than* fee*?* Tick **Show steps** and look at IDF: *bus* is in 1 document and *fee* is in 6.

## Tab 10 · Datasets (Weeks 11–14, for mini-projects)
**Input:** sentiment, 30 rows, seed 42.

**Point out:**
- **Balance:** 10 / 10 / 10 labels, shown in the bar chart.
- The **template** column shows how each row was made.
- **Tick negation and regenerate:** *The bus service is not crowded* is labelled **positive**.
- **Parallel pairs (Hindi):** these are made by the Tab 7 rules, for example *The teacher writes a letter → शिक्षक पत्र लिखता है*.
- **Download** the CSV, ready for a Naive Bayes classifier in Colab.

**Ask the class:** *A model trained only on these templates gets 100% on them. Would it work on real student feedback? How would you test that?*

---

**Wrap-up (2 minutes):** every tab is one Python file with pure functions in `studio/tabs/`. Show `translator.py → en_to_x()` and invite students to pick a project from `docs/Studio_Project_Brief.md`.
