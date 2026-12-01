"""Tests for BhashaSetu Studio: at least one check per tab's logic, plus the app builds.

Run from the repository folder:  python -m pytest tests -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from studio.common import clean_text, setup_nltk, tree_svg  # noqa: E402

setup_nltk()

from studio.tabs import (clir_search, dataset_generator, meaning, morphology, parse_tree, shift_reduce,  # noqa: E402
                         summariser, text_explorer, text_generator, translator)


# ---------------------------------------------------------------- shared
def test_clean_text_keeps_meaningful_zwnj():
    assert clean_text("స్కాలర్‌షిప్  ") == "స్కాలర్‌షిప్"
    assert clean_text("‌పరీక్ష‍") == "పరీక్ష"


# ---------------------------------------------------------------- 1 text explorer
def test_text_explorer_levels():
    r = text_explorer.analyze(text_explorer.SAMPLES[0])
    assert ("Chittoor", "GPE") in r["entities"]
    assert ("She", "Priya Sharma") in r["coref"]
    assert r["speech_acts"][-1][1] == "request (indirect)"
    r2 = text_explorer.analyze(text_explorer.SAMPLES[1])
    assert ("They", "forms") in r2["coref"]


# ---------------------------------------------------------------- 2 parse trees
def test_parse_tree_ambiguity_and_cyk():
    trees, missing = parse_tree.all_parses(parse_tree.TELESCOPE, "I saw the man with the telescope")
    assert len(trees) == 2 and not missing
    words, steps, _ = parse_tree.cyk_steps(parse_tree.TELESCOPE, "I saw the man with the telescope")
    assert any(i == 0 and j == len(words) and a == "S" for i, j, a, _ in steps)
    assert parse_tree.ambiguity_growth()[1] == [1, 2, 4, 8, 16, 32]
    assert "<svg" in tree_svg(trees[0])


# ---------------------------------------------------------------- 3 morphology
def test_morphology_and_unification():
    r = morphology.analyse_word("unhappiness")
    assert r["stem"] == "happy" and r["morphs"] == ["un-", "-ness"]
    assert morphology.analyse_word("studies")["stem"] == "study"
    assert morphology.analyse_word("చదువుతారు")["features"]["NUM"] == "pl"
    assert morphology.unify("[NUM=sg, PER=3]", "[NUM=pl]")["result"] is None
    assert morphology.unify("[NUM=sg]", "[PER=3]")["result"] is not None


# ---------------------------------------------------------------- 4 shift-reduce
def test_shift_reduce_greedy_vs_lookahead():
    g = shift_reduce.SR_GRAMMAR
    assert not shift_reduce.shift_reduce(g, "the man saw the dog", "greedy")["ok"]
    assert shift_reduce.shift_reduce(g, "the man saw the dog", "lookahead")["ok"]
    assert not shift_reduce.shift_reduce(g, "the horse raced past the barn fell", "lookahead")["ok"]   # garden path
    p = shift_reduce.attachment_preferences("I saw the man with the telescope")
    assert p["parses"][p["ma"]]["site"] == "VP" and p["parses"][p["ra"]]["site"] == "NP"


# ---------------------------------------------------------------- 5 meaning
def test_thematic_roles_and_lesk():
    r = meaning.thematic_roles("The form was submitted by Priya on Monday.")
    roles = {role: head for _, role, head in r["roles"]}
    assert r["passive"] and roles["AGENT"] == "priya" and roles["THEME"] == "form" and roles["TIME"] == "monday"
    r2 = meaning.thematic_roles("Ravi wrote the exam in the hall with a blue pen.")
    assert "instrument(e, pen)" in r2["lf"] and "past(e)" in r2["lf"]
    ext = meaning.lesk("I deposited the cheque at the bank before it closed.", "bank", extended=True)
    assert ext["senses"][ext["best"]]["sense"] == "bank.n.09"            # a building where banking is done


# ---------------------------------------------------------------- 6 text generator
def test_ngram_generation_and_perplexity():
    lm = text_generator.train(text_generator.CORPORA[0], 2)
    r = text_generator.generate(lm, "where is the", 10, 1.0, 10, seed=7)
    assert r["generated"] and all(abs(sum(p for _, p in s["adjusted"]) - 1) < 1e-6 or len(s["adjusted"]) == 10 for s in r["steps"])
    rows, _, _ = text_generator.perplexity_table(text_generator.CORPORA[0])
    assert rows[1][1] == "∞" and float(rows[1][3]) < float(rows[1][2])  # bigram: MLE infinite, Kneser-Ney beats add-one


# ---------------------------------------------------------------- 7 translator
def test_translator_rules_both_directions():
    assert translator.translate("Ravi reads a book in the library", "English → Telugu")["output"] == "రవి లైబ్రరీలో పుస్తకం చదువుతాడు"
    assert translator.translate("Priya reads a book in the library", "English → Telugu")["output"].endswith("చదువుతుంది")
    assert translator.translate("the students go to Hyderabad tomorrow", "English → Telugu")["output"] == \
        "విద్యార్థులు రేపు హైదరాబాద్‌కు వెళ్తారు"
    assert translator.translate("Priya writes a letter with a pen", "English → Hindi")["output"] == "प्रिया पेन से पत्र लिखती है"
    assert translator.translate("రవి లైబ్రరీలో పుస్తకం చదువుతాడు", "Telugu → English")["output"] == "Ravi reads the book in the library"
    assert translator.translate("छात्रावास कहाँ है", "Hindi → English")["output"] == "Where is the hostel"
    assert translator.bleu("where is the library", "where is the library") == 1.0
    fs, es, m = translator.alignment("హాస్టల్ ఫీజు ఎంత", "how much is the hostel fee", "te")
    assert m[0][es.index("hostel")] == max(m[0])


# ---------------------------------------------------------------- 8 summariser
def test_summariser_matches_package():
    for a in summariser.ARTICLES:
        for m in ("lead", "luhn", "textrank"):
            r = summariser.summarise(a["text"], m, 2)
            assert r["summary"] == r["package_summary"] and len(r["chosen"]) == 2


# ---------------------------------------------------------------- 9 CLIR
def test_clir_translation_improves_recall():
    _, p_on, r_on = clir_search.evaluate(True)
    _, p_off, r_off = clir_search.evaluate(False)
    assert r_on > r_off and p_on > p_off
    s = clir_search.search_steps("హాస్టల్ ఫీజు ఎంత", True)
    assert [d for d, _ in s["merged"][:2]] == [d for d, _, _ in clir_search.ENGINE.search("హాస్టల్ ఫీజు ఎంత", 2)]


# ---------------------------------------------------------------- 10 datasets
def test_dataset_generator():
    df = dataset_generator.make_dataset(dataset_generator.TYPES[0], 30)
    assert set(df["label"]) == {"positive", "negative", "neutral"} and len(df) == 30
    ner = dataset_generator.make_dataset(dataset_generator.TYPES[1], 10)
    for toks, tags in zip(ner["tokens"], ner["tags"]):
        assert len(toks.split()) == len(tags.split())
    par = dataset_generator.make_dataset(dataset_generator.TYPES[2], 10, lang="hi")
    assert len(par) == 10 and par["translation"].str.len().min() > 0
    assert len(dataset_generator.make_dataset(dataset_generator.TYPES[1], 10, seed=1)) == 10


# ---------------------------------------------------------------- app
def test_app_builds():
    from studio.app import TABS, build_app
    demo = build_app()
    assert demo is not None and len(TABS) == 10
