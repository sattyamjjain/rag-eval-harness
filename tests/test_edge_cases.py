"""Edge cases the 'build-and-break' fixture swap is likely to throw at the pipeline."""
import pytest

from evaluator import io_utils
from evaluator.checks import evaluate_pair, run_checks
from evaluator.io_utils import InputError
from evaluator.retrieval import run_retrieval
from evaluator.schemas import CandidateAnswers, KBDoc, Query, RetrievedDoc


def test_small_kb_returns_fewer_than_top_n():
    kb = [KBDoc(doc_id="A", title="Only", text="cats meow softly")]
    rec = run_retrieval(kb, [Query(query_id="Q1", user_question="cats meow")])[0]
    assert len(rec.retrieved) == 1  # corpus smaller than TOP_N -> return what exists, no crash


def test_duplicate_query_id_rejected():
    kb = [KBDoc(doc_id="D1", title="t", text="x")]
    queries = [Query(query_id="Q1", user_question="a"), Query(query_id="Q1", user_question="b")]
    cands = [CandidateAnswers(query_id="Q1", answers={"prompt_a": "x"})]
    with pytest.raises(InputError):
        io_utils._check_unique(kb, queries, cands)


def test_inconsistent_variant_sets_rejected():
    cands = [
        CandidateAnswers(query_id="Q1", answers={"prompt_a": "x", "prompt_b": "y"}),
        CandidateAnswers(query_id="Q2", answers={"prompt_a": "x"}),
    ]
    with pytest.raises(InputError):
        io_utils._check_variants(cands)


def test_query_answer_misalignment_rejected():
    queries = [Query(query_id="Q1", user_question="a")]
    cands = [CandidateAnswers(query_id="Q2", answers={"prompt_a": "x"})]
    with pytest.raises(InputError):
        io_utils._check_alignment(queries, cands)


def test_more_than_two_variants_processed_dynamically():
    kb = [KBDoc(doc_id="D2", title="Withdrawal review",
                text="reviews complete within 24 hours for security checks")]
    queries = [Query(query_id="Q1", user_question="how long withdrawal review",
                     expected_doc_ids=["D2"], must_include_any=["24 hours"], must_not_claim=["instant"])]
    cands = [CandidateAnswers(query_id="Q1", answers={
        "prompt_a": "24 hours for security checks",
        "prompt_b": "instant",
        "prompt_c": "about 24 hours, sometimes longer",
    })]
    variants = io_utils._check_variants(cands)
    scores, _ = run_checks(queries, cands, run_retrieval(kb, queries))
    assert len(scores) == 3
    assert {s.variant for s in scores} == set(variants)


def test_empty_must_include_is_vacuous_pass():
    doc = RetrievedDoc(doc_id="D2", score=1.0, title="t", text="reviews complete within 24 hours")
    score = evaluate_pair(Query(query_id="Q1", user_question="x", must_include_any=[]),
                          "prompt_a", "anything at all", [doc])
    assert score.must_include_pass is True


def test_missing_risk_level_defaults_to_medium():
    q = Query(query_id="Q1", user_question="x")
    assert q.risk_level == "medium"
