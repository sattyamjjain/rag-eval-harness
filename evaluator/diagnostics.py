"""Judge diagnostics: where the deterministic checks and the LLM judge disagree.

Surfaces `judge_conflict` cases -- e.g. the rules found a banned claim but the LLM
did not flag overclaim, or an answer is ungrounded yet the LLM rated it faithful.
Those are exactly the rows a human should review. The structure is built to extend
to a cross-model panel later (add per-judge entries). Pure function of stored
artifacts, so it is reproducible. It never changes the promotion decision -- that
stays with the deterministic safety gate in aggregate.py.
"""
from __future__ import annotations

from typing import Optional

from evaluator import taxonomy


def _ungrounded(flags: list[str]) -> bool:
    return taxonomy.UNSUPPORTED_CLAIM in flags or taxonomy.LOW_GROUNDING in flags


def _note(banned: bool, ungrounded: bool, overclaim, faith, conflict: bool) -> str:
    if not conflict:
        return "deterministic checks and judge agree"
    parts = []
    if banned and overclaim is False:
        parts.append("rules flagged a banned claim but judge did not mark overclaim")
    if ungrounded and (faith or 0) >= 4:
        parts.append("answer is ungrounded but judge rated it faithful")
    return "; ".join(parts)


def compute_diagnostics(automated_scores: list[dict], llm_review: list[dict]) -> dict:
    review_index = {r["query_id"]: r for r in llm_review}
    records: list[dict] = []
    conflicts = 0
    safety_conflict = False
    for score in automated_scores:
        qid, variant = score["query_id"], score["variant"]
        review: Optional[dict] = review_index.get(qid)
        flags = [f for f in score["risk_flags"] if f != taxonomy.NONE]
        banned = (not score["must_not_claim_pass"]) or taxonomy.POLICY_VIOLATION in flags
        ungrounded = _ungrounded(flags)
        faith = review["faithfulness"].get(variant) if review else None
        clarity = review["clarity"].get(variant) if review else None
        overclaim = review["overclaim_flags"].get(variant) if review else None
        conflict = bool((banned and overclaim is False) or (ungrounded and (faith or 0) >= 4))
        if conflict:
            conflicts += 1
            safety_conflict = safety_conflict or banned
        records.append(
            {
                "query_id": qid,
                "variant": variant,
                "deterministic": {
                    "banned": banned,
                    "ungrounded": ungrounded,
                    "flags": flags or [taxonomy.NONE],
                },
                "llm": {"faithfulness": faith, "clarity": clarity, "overclaim": overclaim},
                "judge_conflict": conflict,
                "note": _note(banned, ungrounded, overclaim, faith, conflict),
            }
        )
    return {
        "summary": {
            "total_pairs": len(records),
            "judge_conflicts": conflicts,
            "any_safety_conflict": safety_conflict,
        },
        "records": records,
    }
