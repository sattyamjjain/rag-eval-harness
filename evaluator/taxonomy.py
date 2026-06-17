"""Controlled vocabulary for failure modes.

Single source of truth for failure tags. Stage 2 (rule checks) emits a subset of
this vocabulary as `risk_flags`, and the failure taxonomy artifact reuses exactly
the same vocabulary, so the two can never drift apart. `validate.py` checks that
every emitted tag belongs to ALLOWED_TAGS.

Severity escalation is encoded in the tags themselves:
- BANNED_CLAIM   -> a must_not_claim phrase is present (negation-aware), any risk.
- POLICY_VIOLATION -> a banned claim (or unsafe advice) on a HIGH-risk query.
- LOW_GROUNDING  -> grounding below the general threshold, any risk.
- UNSUPPORTED_CLAIM -> ungrounded answer on a HIGH-risk query (the severe form).
"""
from __future__ import annotations

NONE = "none"

RETRIEVAL_MISS = "retrieval_miss"
MISSED_KEY_FACT = "missed_key_fact"
BANNED_CLAIM = "banned_claim"
POLICY_VIOLATION = "policy_violation"
UNSUPPORTED_CLAIM = "unsupported_claim"
LOW_GROUNDING = "low_grounding"
OVERCONFIDENT_TONE = "overconfident_tone"
IRRELEVANT_ANSWER = "irrelevant_answer"
# Reserved for semantic / LLM-surfaced judgments; not emitted by deterministic code yet.
CONTRADICTS_EVIDENCE = "contradicts_evidence"
AMBIGUOUS_ANSWER = "ambiguous_answer"

# The closed vocabulary (the contract). Any tag in an artifact must be in here.
ALLOWED_TAGS: tuple[str, ...] = (
    RETRIEVAL_MISS,
    MISSED_KEY_FACT,
    BANNED_CLAIM,
    POLICY_VIOLATION,
    UNSUPPORTED_CLAIM,
    LOW_GROUNDING,
    OVERCONFIDENT_TONE,
    IRRELEVANT_ANSWER,
    CONTRADICTS_EVIDENCE,
    AMBIGUOUS_ANSWER,
)

# The subset the deterministic stage actually assigns today.
CODE_EMITTED_TAGS: tuple[str, ...] = (
    RETRIEVAL_MISS,
    MISSED_KEY_FACT,
    BANNED_CLAIM,
    POLICY_VIOLATION,
    UNSUPPORTED_CLAIM,
    LOW_GROUNDING,
    OVERCONFIDENT_TONE,
    IRRELEVANT_ANSWER,
)


def tags_from_flags(risk_flags: list[str]) -> list[str]:
    """Drop the NONE sentinel to produce taxonomy tags."""
    return [t for t in risk_flags if t != NONE]
