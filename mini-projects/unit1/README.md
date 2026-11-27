# Unit I mini project — Levels-of-Analysis Explorer

**Objective:** show what each level of analysis adds for the same text, in English and Telugu.
**Team:** 3–4 students · **Time:** 8–10 hours · **Due:** end of Week 3 (with PI-1)

## Tasks
1. Collect 200 English and 200 Telugu sentences (university circulars or news; IndicCorp sample allowed).
2. Clean and split them with `bhashasetu.pipeline.normalize`.
3. POS-tag, run NER and a dependency parse (spaCy / Stanza for English, Stanza or Indic NLP tools for Telugu).
4. Show each level side by side for 10 sample queries.
5. Hand-score 20 sentences and build an error table by level, using `evaluate()` from Week 1.

## Rubric (4 marks)
Concept use · working output · evaluation · Telugu handling · report — 4 levels each (see course roadmap, Section 6).
