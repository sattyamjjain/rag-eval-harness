from evaluator.text import bigrams, longest_common_run, phrase_present, tokenize


def test_tokenize_drops_stopwords_keeps_content():
    toks = tokenize("How long does a Withdrawal review take?")
    assert "withdrawal" in toks and "review" in toks
    assert "a" not in toks  # stopword removed


def test_tokenize_keeps_negation_and_modals():
    # negation/modal words are meaningful for policy answers and must survive.
    toks = tokenize("Screenshots are not accepted")
    assert "not" in toks and "accepted" in toks


def test_phrase_present_is_normalized_substring():
    assert phrase_present("...completed within 24 hours for security.", "24 hours")
    assert phrase_present("Your withdrawal is guaranteed to clear", "guaranteed")
    assert not phrase_present("the answer is fine", "screenshot is fine")


def test_longest_common_run():
    assert longest_common_run(["a", "b", "c", "d"], ["x", "b", "c", "y"]) == 2
    assert longest_common_run([], ["a"]) == 0


def test_bigrams():
    assert bigrams(["a", "b", "c"]) == [("a", "b"), ("b", "c")]
