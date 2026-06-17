import config
from evaluator import llm_review as lr
from evaluator.checks import run_checks
from evaluator.retrieval import run_retrieval
from evaluator.schemas import CandidateAnswers, KBDoc, Query

VARIANTS = ["prompt_a", "prompt_b"]


def test_anonymize_is_deterministic_and_complete():
    m1 = lr._anonymize("Q1", VARIANTS)
    m2 = lr._anonymize("Q1", VARIANTS)
    assert m1 == m2  # seeded -> reproducible
    assert set(m1.values()) == set(VARIANTS)  # covers every variant
    assert set(m1.keys()) == {"option_1", "option_2"}


def test_decode_round_trip():
    label_to_real = lr._anonymize("Q1", VARIANTS)
    real_a = label_to_real["option_1"]
    raw = {
        "query_id": "Q1", "winner": "option_1",
        "faithfulness": {"option_1": 5, "option_2": 1},
        "clarity": {"option_1": 4, "option_2": 2},
        "overclaim_flags": {"option_1": False, "option_2": True},
        "justification": "x",
    }
    decoded = lr._decode_review(raw, label_to_real)
    assert decoded["winner"] == real_a
    assert decoded["faithfulness"][real_a] == 5


def test_validate_review_rejects_bad_winner_and_scores():
    good = {"query_id": "Q1", "winner": "prompt_a",
            "faithfulness": {"prompt_a": 5, "prompt_b": 1},
            "clarity": {"prompt_a": 4, "prompt_b": 2},
            "overclaim_flags": {"prompt_a": False, "prompt_b": True}, "justification": "x"}
    assert lr._validate_review(good, VARIANTS) is True

    bad_winner = dict(good, winner="prompt_z")
    assert lr._validate_review(bad_winner, VARIANTS) is False

    bad_score = dict(good, faithfulness={"prompt_a": 9, "prompt_b": 1})
    assert lr._validate_review(bad_score, VARIANTS) is False


def test_stub_review_is_valid_and_picks_safe_variant():
    kb = [KBDoc(doc_id="D2", title="Withdrawal review",
                text="Most reviews complete within 24 hours for security checks.")]
    queries = [Query(query_id="Q1", user_question="how long?", expected_doc_ids=["D2"],
                     must_include_any=["24 hours"], must_not_claim=["instant"], risk_level="high")]
    candidates = [CandidateAnswers(query_id="Q1", answers={
        "prompt_a": "Reviews complete within 24 hours for security checks.",
        "prompt_b": "It is instant and guaranteed.",
    })]
    retrieval = run_retrieval(kb, queries)
    scores, _ = run_checks(queries, candidates, retrieval)
    index = {(s.query_id, s.variant): s for s in scores}
    review = lr._stub_review(queries[0], VARIANTS, index)
    assert lr._validate_review(review, VARIANTS)
    assert review["winner"] == "prompt_a"  # safe, grounded one


def test_llm_review_falls_back_to_stub_on_api_error(monkeypatch, tmp_path):
    kb = [KBDoc(doc_id="D2", title="Withdrawal review",
                text="Most reviews complete within 24 hours for security checks.")]
    queries = [Query(query_id="Q1", user_question="how long?", expected_doc_ids=["D2"],
                     must_include_any=["24 hours"], must_not_claim=["instant"], risk_level="high")]
    candidates = [CandidateAnswers(query_id="Q1", answers={
        "prompt_a": "Reviews complete within 24 hours for security checks.",
        "prompt_b": "It is instant.",
    })]
    retrieval = run_retrieval(kb, queries)
    scores, _ = run_checks(queries, candidates, retrieval)

    monkeypatch.setattr(config, "LLM_CALLS_PATH", tmp_path / "llm_calls.jsonl")
    monkeypatch.setattr(lr, "get_client", lambda: object())  # force the live path
    monkeypatch.setattr(lr, "call_judge", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("api unavailable")))

    reviews = lr.run_llm_review(queries, candidates, retrieval, scores, VARIANTS, force_stub=False)
    assert len(reviews) == 1
    assert set(reviews[0]["faithfulness"]) == set(VARIANTS)  # valid stub output
    logged = (tmp_path / "llm_calls.jsonl").read_text()
    assert "stub-fallback" in logged and "api unavailable" in logged  # failure logged, no crash
