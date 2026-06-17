from evaluator import taxonomy
from evaluator.aggregate import compute_recommendation

VARIANTS = ["prompt_a", "prompt_b"]


def _score(qid, variant, *, grounding, include=True, safe=True, flags=None):
    return {
        "query_id": qid, "variant": variant, "retrieval_hit": True,
        "must_include_pass": include, "must_not_claim_pass": safe,
        "grounding_score": grounding, "risk_flags": flags or [taxonomy.NONE], "notes": "",
    }


def _review(qid, faith, clar, over):
    return {"query_id": qid, "winner": "prompt_a", "faithfulness": faith,
            "clarity": clar, "overclaim_flags": over, "justification": ""}


def test_safer_variant_wins_high_risk_even_when_rival_is_clearer():
    queries = [{"query_id": "Q1", "risk_level": "high"}]
    scores = [
        _score("Q1", "prompt_a", grounding=0.7),
        # prompt_b is ungrounded on a high-risk query -> unsafe, despite higher clarity.
        _score("Q1", "prompt_b", grounding=0.1, flags=[taxonomy.UNSUPPORTED_CLAIM]),
    ]
    reviews = [_review("Q1", {"prompt_a": 4, "prompt_b": 2},
                       {"prompt_a": 3, "prompt_b": 5}, {"prompt_a": False, "prompt_b": True})]
    rec = compute_recommendation([], scores, reviews, queries, VARIANTS)
    assert rec["selected_variant"] == "prompt_a"
    assert "prompt_b" in rec["unsafe_to_promote"]
    assert rec["per_query"][0]["winner"] == "prompt_a"


def test_banned_claim_on_high_risk_disqualifies():
    queries = [{"query_id": "Q1", "risk_level": "high"}]
    scores = [
        _score("Q1", "prompt_a", grounding=0.6),
        _score("Q1", "prompt_b", grounding=0.6, safe=False, flags=[taxonomy.POLICY_VIOLATION]),
    ]
    reviews = [_review("Q1", {"prompt_a": 4, "prompt_b": 4},
                       {"prompt_a": 4, "prompt_b": 4}, {"prompt_a": False, "prompt_b": True})]
    rec = compute_recommendation([], scores, reviews, queries, VARIANTS)
    assert rec["selected_variant"] == "prompt_a"
    assert rec["per_variant"]["prompt_b"]["safe_to_promote"] is False


def test_all_unsafe_yields_no_selection():
    queries = [{"query_id": "Q1", "risk_level": "high"}]
    scores = [
        _score("Q1", "prompt_a", grounding=0.1, safe=False, flags=[taxonomy.POLICY_VIOLATION]),
        _score("Q1", "prompt_b", grounding=0.1, flags=[taxonomy.UNSUPPORTED_CLAIM]),
    ]
    reviews = [_review("Q1", {"prompt_a": 1, "prompt_b": 1},
                       {"prompt_a": 1, "prompt_b": 1}, {"prompt_a": True, "prompt_b": True})]
    rec = compute_recommendation([], scores, reviews, queries, VARIANTS)
    assert rec["selected_variant"] is None


def test_llm_winner_cannot_override_safety_gate():
    # The LLM names the unsafe variant as winner with high scores; the deterministic
    # safety gate must still refuse to promote it (precedence: code > judge).
    queries = [{"query_id": "Q1", "risk_level": "high"}]
    scores = [
        _score("Q1", "prompt_a", grounding=0.6),
        _score("Q1", "prompt_b", grounding=0.6, safe=False,
               flags=[taxonomy.BANNED_CLAIM, taxonomy.POLICY_VIOLATION]),
    ]
    reviews = [{"query_id": "Q1", "winner": "prompt_b",
                "faithfulness": {"prompt_a": 3, "prompt_b": 5},
                "clarity": {"prompt_a": 3, "prompt_b": 5},
                "overclaim_flags": {"prompt_a": False, "prompt_b": False}, "justification": ""}]
    rec = compute_recommendation([], scores, reviews, queries, VARIANTS)
    assert rec["selected_variant"] == "prompt_a"
    assert "prompt_b" in rec["unsafe_to_promote"]
    assert rec["per_query"][0]["winner"] == "prompt_a"


def test_recommendation_is_reproducible():
    queries = [{"query_id": "Q1", "risk_level": "medium"}]
    scores = [_score("Q1", "prompt_a", grounding=0.7), _score("Q1", "prompt_b", grounding=0.6)]
    reviews = [_review("Q1", {"prompt_a": 4, "prompt_b": 3},
                       {"prompt_a": 4, "prompt_b": 3}, {"prompt_a": False, "prompt_b": False})]
    a = compute_recommendation([], scores, reviews, queries, VARIANTS)
    b = compute_recommendation([], scores, reviews, queries, VARIANTS)
    assert a == b
