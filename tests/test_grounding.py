from evaluator.checks import grounding_score

EVIDENCE = (
    "Withdrawal review: Withdrawals may be placed into manual review for security "
    "checks. Most reviews complete within 24 hours."
)


def test_grounded_answer_scores_high():
    answer = "Withdrawal reviews complete within 24 hours for security checks."
    score, _ = grounding_score(answer, EVIDENCE)
    assert score >= 0.5


def test_ungrounded_answer_scores_low():
    answer = "Your withdrawal is guaranteed to clear instantly with no risk whatsoever."
    score, _ = grounding_score(answer, EVIDENCE)
    assert score < 0.35


def test_empty_answer_is_zero():
    score, detail = grounding_score("", EVIDENCE)
    assert score == 0.0 and detail["max_run"] == 0


def test_verbatim_quote_boosts_overlap():
    answer = "manual review for security checks"
    _, detail = grounding_score(answer, EVIDENCE)
    assert detail["quote_overlap"] > 0.0
    assert detail["max_run"] >= 3
