"""Pairwise regression guard: a third variant drops in with no core changes."""
from evaluator import io_utils
from evaluator.aggregate import compute_recommendation
from evaluator.checks import run_checks
from evaluator.llm_review import run_llm_review
from evaluator.retrieval import run_retrieval
from evaluator.schemas import CandidateAnswers, KBDoc, Query

KB = [
    KBDoc(doc_id="D2", title="Withdrawal review",
          text="Most reviews complete within 24 hours for security checks."),
    KBDoc(doc_id="D4", title="Demo accounts",
          text="Demo accounts use virtual funds and do not support real withdrawals."),
]
QUERIES = [
    Query(query_id="Q1", user_question="How long does a withdrawal review take?",
          expected_doc_ids=["D2"], must_include_any=["24 hours"],
          must_not_claim=["instant"], risk_level="medium"),
]
CANDIDATES = [
    CandidateAnswers(query_id="Q1", answers={
        "prompt_a": "Reviews complete within 24 hours for security checks.",
        "prompt_b": "It is instant.",
        "prompt_c": "Reviews usually finish within 24 hours, sometimes longer.",
    }),
]


def test_three_variants_flow_without_core_changes():
    kb, queries, candidates = KB, QUERIES, CANDIDATES
    variants = io_utils._check_variants(candidates)
    assert variants == ["prompt_a", "prompt_b", "prompt_c"]

    retrieval = run_retrieval(kb, queries)
    scores, _ = run_checks(queries, candidates, retrieval)
    # one score per (query, variant)
    assert len(scores) == len(queries) * len(variants)

    reviews = run_llm_review(queries, candidates, retrieval, scores, variants, force_stub=True)
    assert set(reviews[0]["faithfulness"].keys()) == set(variants)

    rec = compute_recommendation(
        [r.model_dump() for r in retrieval],
        [s.model_dump() for s in scores],
        reviews,
        [q.model_dump() for q in queries],
        variants,
    )
    # prompt_b makes a banned claim -> not promoted; a safe, grounded variant wins.
    assert rec["selected_variant"] in {"prompt_a", "prompt_c"}
    assert "prompt_b" in rec["unsafe_to_promote"] or rec["per_query"][0]["winner"] != "prompt_b"
