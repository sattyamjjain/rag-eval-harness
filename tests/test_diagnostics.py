from evaluator import taxonomy
from evaluator.diagnostics import compute_diagnostics


def _score(qid, variant, **kw):
    base = dict(query_id=qid, variant=variant, retrieval_hit=True, must_include_pass=True,
                must_not_claim_pass=True, grounding_score=0.7, risk_flags=[taxonomy.NONE], notes="")
    base.update(kw)
    return base


def _review(qid, faith, clar, over):
    return {"query_id": qid, "winner": "prompt_a", "faithfulness": faith,
            "clarity": clar, "overclaim_flags": over, "justification": ""}


def test_conflict_when_rules_flag_banned_but_judge_is_lenient():
    scores = [_score("Q1", "prompt_b", must_not_claim_pass=False,
                     risk_flags=[taxonomy.BANNED_CLAIM])]
    reviews = [_review("Q1", {"prompt_a": 5, "prompt_b": 4}, {"prompt_a": 5, "prompt_b": 4},
                       {"prompt_a": False, "prompt_b": False})]
    diag = compute_diagnostics(scores, reviews)
    assert diag["records"][0]["judge_conflict"] is True
    assert diag["summary"]["any_safety_conflict"] is True


def test_conflict_when_ungrounded_but_judge_rates_faithful():
    scores = [_score("Q1", "prompt_b", grounding_score=0.1, risk_flags=[taxonomy.LOW_GROUNDING])]
    reviews = [_review("Q1", {"prompt_a": 5, "prompt_b": 5}, {"prompt_a": 5, "prompt_b": 5},
                       {"prompt_a": False, "prompt_b": False})]
    diag = compute_diagnostics(scores, reviews)
    assert diag["records"][0]["judge_conflict"] is True


def test_agreement_produces_no_conflict():
    scores = [_score("Q1", "prompt_a")]
    reviews = [_review("Q1", {"prompt_a": 5}, {"prompt_a": 5}, {"prompt_a": False})]
    diag = compute_diagnostics(scores, reviews)
    assert diag["records"][0]["judge_conflict"] is False
    assert diag["summary"]["judge_conflicts"] == 0
