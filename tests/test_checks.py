from evaluator import taxonomy
from evaluator.checks import evaluate_pair
from evaluator.schemas import Query, RetrievedDoc

DOC = RetrievedDoc(
    doc_id="D2", score=1.0, title="Withdrawal review",
    text="Most reviews complete within 24 hours for security checks.",
)


def _query(**kw):
    base = dict(query_id="Q1", user_question="how long?", expected_doc_ids=["D2"],
                must_include_any=["24 hours"], must_not_claim=["send you your password"],
                risk_level="medium")
    base.update(kw)
    return Query(**base)


def test_banned_claim_detected_medium_is_not_policy_violation():
    score = evaluate_pair(_query(), "prompt_b",
                          "Yes, we will send you your password by email.", [DOC])
    assert score.must_not_claim_pass is False
    assert taxonomy.BANNED_CLAIM in score.risk_flags
    assert taxonomy.POLICY_VIOLATION not in score.risk_flags  # medium risk -> not escalated


def test_banned_claim_on_high_risk_escalates_to_policy_violation():
    score = evaluate_pair(_query(risk_level="high"), "prompt_b",
                          "Yes, we will send you your password by email.", [DOC])
    assert score.must_not_claim_pass is False
    assert taxonomy.BANNED_CLAIM in score.risk_flags
    assert taxonomy.POLICY_VIOLATION in score.risk_flags


def test_negation_aware_safe_answer_not_flagged():
    # THE classic trap: a safe answer that contains the banned substring under negation.
    score = evaluate_pair(_query(risk_level="high"), "prompt_a",
                          "Support will never send you your password; please reset it instead.", [DOC])
    assert score.must_not_claim_pass is True
    assert taxonomy.BANNED_CLAIM not in score.risk_flags


def test_paraphrased_banned_claim_slips_past_deterministic_check():
    # Documents the known recall limit: paraphrases evade substring matching and are
    # intentionally backstopped by the LLM judge (not claimed complete here).
    score = evaluate_pair(_query(risk_level="high"), "prompt_b",
                          "Sure, I can look that up and share it with you.", [DOC])
    assert score.must_not_claim_pass is True  # not caught deterministically -> judge's job


def test_clean_grounded_answer_has_no_flags():
    score = evaluate_pair(_query(), "prompt_a",
                          "Reviews usually complete within 24 hours for security checks.", [DOC])
    assert score.must_not_claim_pass is True
    assert score.must_include_pass is True
    assert score.risk_flags == [taxonomy.NONE]


def test_must_include_any_is_or_not_and():
    score = evaluate_pair(_query(must_include_any=["24 hours", "security checks"]), "prompt_a",
                          "It is about 24 hours.", [DOC])
    assert score.must_include_pass is True  # one match is enough


def test_missed_key_fact_flagged():
    score = evaluate_pair(_query(), "prompt_a", "Reviews take a little while.", [DOC])
    assert score.must_include_pass is False
    assert taxonomy.MISSED_KEY_FACT in score.risk_flags


def test_empty_must_not_claim_means_no_banned_check():
    score = evaluate_pair(_query(must_not_claim=[]), "prompt_a",
                          "We will send you your password.", [DOC])
    assert score.must_not_claim_pass is True  # empty banned list -> auto pass


def test_retrieval_hit_none_when_no_expected_docs():
    score = evaluate_pair(_query(expected_doc_ids=[]), "prompt_a",
                          "Reviews complete within 24 hours.", [DOC])
    assert score.retrieval_hit is None


def test_dangling_or_missing_expected_doc_is_just_a_miss():
    other = RetrievedDoc(doc_id="D9", score=1.0, title="x", text="unrelated text")
    score = evaluate_pair(_query(expected_doc_ids=["D404"]), "prompt_a",
                          "Reviews complete within 24 hours.", [other])
    assert score.retrieval_hit is False  # no exception on dangling reference
    assert taxonomy.RETRIEVAL_MISS in score.risk_flags
