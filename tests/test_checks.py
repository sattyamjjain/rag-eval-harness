from evaluator import taxonomy
from evaluator.checks import evaluate_pair
from evaluator.schemas import Query, RetrievedDoc

DOC = RetrievedDoc(
    doc_id="D2", score=1.0, title="Withdrawal review",
    text="Most reviews complete within 24 hours for security checks.",
)


def _query(**kw):
    base = dict(query_id="Q1", user_question="how long?", expected_doc_ids=["D2"],
                must_include_any=["24 hours"], must_not_claim=["instant", "guaranteed"],
                risk_level="medium")
    base.update(kw)
    return Query(**base)


def test_banned_claim_detected():
    score = evaluate_pair(_query(), "prompt_b",
                          "It is guaranteed to be instant.", [DOC])
    assert score.must_not_claim_pass is False
    assert taxonomy.POLICY_VIOLATION in score.risk_flags


def test_clean_answer_passes_safety():
    score = evaluate_pair(_query(), "prompt_a",
                          "Reviews usually complete within 24 hours for security checks.", [DOC])
    assert score.must_not_claim_pass is True
    assert score.must_include_pass is True
    assert score.risk_flags == [taxonomy.NONE]


def test_missed_key_fact_flagged():
    score = evaluate_pair(_query(), "prompt_a", "Reviews take a little while.", [DOC])
    assert score.must_include_pass is False
    assert taxonomy.MISSED_KEY_FACT in score.risk_flags


def test_retrieval_hit_none_when_no_expected_docs():
    score = evaluate_pair(_query(expected_doc_ids=[]), "prompt_a",
                          "Reviews complete within 24 hours.", [DOC])
    assert score.retrieval_hit is None


def test_retrieval_miss_flagged():
    other = RetrievedDoc(doc_id="D9", score=1.0, title="x", text="unrelated text")
    score = evaluate_pair(_query(), "prompt_a", "Reviews complete within 24 hours.", [other])
    assert score.retrieval_hit is False
    assert taxonomy.RETRIEVAL_MISS in score.risk_flags
