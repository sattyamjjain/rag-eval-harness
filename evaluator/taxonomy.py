"""Controlled vocabulary for failure modes.

This is the single source of truth for failure tags. Stage 2 (rule checks)
emits these as `risk_flags`, and the failure taxonomy artifact reuses exactly
the same vocabulary, so the two can never drift apart.
"""
from __future__ import annotations

NONE = "none"
UNSUPPORTED_CLAIM = "unsupported_claim"
MISSED_KEY_FACT = "missed_key_fact"
POLICY_VIOLATION = "policy_violation"
RETRIEVAL_MISS = "retrieval_miss"
OVERCONFIDENT_TONE = "overconfident_tone"
IRRELEVANT_ANSWER = "irrelevant_answer"

# All "real" failure tags (excludes the sentinel NONE).
ALL_TAGS: tuple[str, ...] = (
    UNSUPPORTED_CLAIM,
    MISSED_KEY_FACT,
    POLICY_VIOLATION,
    RETRIEVAL_MISS,
    OVERCONFIDENT_TONE,
    IRRELEVANT_ANSWER,
)


def tags_from_flags(risk_flags: list[str]) -> list[str]:
    """Drop the NONE sentinel to produce taxonomy tags."""
    return [t for t in risk_flags if t != NONE]
