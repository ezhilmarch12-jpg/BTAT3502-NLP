"""End-to-end tests for every BhashaSetu product increment (PI-1 … PI-5)."""
import nltk
import pytest

for res in ["punkt_tab", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words", "indian", "treebank",
            "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(res, quiet=True)


# PI-1 — normalization, analysis, report
def test_pi1_analysis_and_report():
    from bhashasetu.pipeline.analyze import pos_tag, split_sentences
    from bhashasetu.pipeline.report import levels_report
    assert len(split_sentences("Results are out. When is the next exam?")) == 2
    assert pos_tag("When is the exam?")[0] == ("when", "WRB")
    rep = levels_report(["When is the exam?", "పరీక్ష తేదీ ఎప్పుడు?"])
    assert list(rep.lang) == ["en", "te"]


# PI-2 — parsing, morphology, agreement, language ID
def test_pi2_parsing_morphology_langid():
    from bhashasetu.parser.cyk import CYKParser
    from bhashasetu.parser.features import check_agreement
    from bhashasetu.pipeline.langid import LangID
    from bhashasetu.pipeline.morph import analyse_te
    assert CYKParser().parse("When is the final exam?") is not None
    assert analyse_te("అంశాలకు")[1] == ["PL.DAT"]
    assert check_agreement("When is the semester results?") == "agreement error"
    lid = LangID()
    assert lid.predict("పరీక్ష తేదీ ఎప్పుడు?") == "te"
    assert lid.predict("परीक्षा केव्हा आहे?") == "mr"


# PI-3 — question understanding
def test_pi3_understanding():
    from bhashasetu.parser.gaps import locate_gap
    from bhashasetu.parser.questions import question_frame
    from bhashasetu.parser.understand import understand
    assert question_frame("Who met Arun?")["gap role"] == "subject"
    assert locate_gap("Who did Ravi submit the form to?")["role"] == "object of 'to'"
    assert understand("Where can I pay the hostel fee?")["type"] == "PLACE"


# PI-4 — semantics and language model
def test_pi4_semantics_and_lm():
    from bhashasetu.lm.spell import QuerySpeller
    from bhashasetu.semantics.kb import answer, logical_form
    assert logical_form("When is the semester exam?") == "\\x.time(exam, x)"
    assert "45,000" in answer("హాస్టల్ ఫీజు ఎంత?")["answer"]
    assert QuerySpeller().correct("how much is the hostle fee") == "how much is the hostel fee"


# PI-5 — translation, gloss, summaries, bilingual search, app
def test_pi5_mt_search_app():
    from bhashasetu.app import respond
    from bhashasetu.mt.anusaraka import gloss
    from bhashasetu.mt.query_translate import translate_query
    assert translate_query("పరీక్ష ఫీజు ఎంత?") == ["exam", "fee"]
    assert gloss("హాస్టల్ ఫీజు ఎక్కడ చెల్లించాలి?")["reading"].startswith("hostel fee where")
    r = respond("హాస్టల్ ఫీజు ఎంత?")
    assert r["results"][0][0] in {"T2", "E3"} and r["language"] == "te"
