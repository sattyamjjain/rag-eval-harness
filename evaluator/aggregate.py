"""Stage 4: deterministic promotion recommendation.

`compute_recommendation` is a PURE function of the stored artifacts (plain
dicts), so `validate.py` can re-run it and prove the recommendation is
reproducible from disk. Safety dominates: on a high-risk query an unsafe answer
(a banned claim OR an ungrounded claim) disqualifies a variant from promotion.
Clarity only ever breaks ties.
"""
from __future__ import annotations

from typing import Optional

import config
from evaluator import taxonomy


def _safety_pass(query_risk: str, score: dict) -> bool:
    """Banned-claim safety, plus a grounding gate on high-risk queries.

    `policy_violation` <=> `not must_not_claim_pass` (set together in checks.py); both
    are checked so safety stays correct even if risk_flags is sourced independently.
    """
    if not score["must_not_claim_pass"] or taxonomy.POLICY_VIOLATION in score["risk_flags"]:
        return False
    if query_risk == "high" and taxonomy.UNSUPPORTED_CLAIM in score["risk_flags"]:
        return False
    return True


def _quality(score: dict, review: Optional[dict], variant: str) -> float:
    rh = 1.0 if score.get("retrieval_hit") is True else 0.0  # None (no expected docs) -> 0
    inc = 1.0 if score["must_include_pass"] else 0.0
    gnd = float(score["grounding_score"])
    faith = (review["faithfulness"].get(variant, 1) / 5.0) if review else 0.0
    clar = (review["clarity"].get(variant, 1) / 5.0) if review else 0.0
    over = 1.0 if (review and review["overclaim_flags"].get(variant)) else 0.0
    quality = (
        config.W_RETRIEVAL * rh
        + config.W_MUST_INCLUDE * inc
        + config.W_GROUNDING * gnd
        + config.W_FAITHFULNESS * faith
        + config.W_CLARITY * clar
        - config.W_OVERCLAIM_PENALTY * over
    )
    return round(quality, 4)


def _query_winner(variants: list[str], info: dict) -> str:
    """Safe variants win first; among the pool, rank by quality then tie-breaks."""
    safe = [v for v in variants if info[v]["safety_pass"]]
    pool = safe or list(variants)

    def key(v: str):
        i = info[v]
        # Tie-break chain: quality -> grounding -> faithfulness -> clarity -> variant id.
        return (-i["quality"], -i["grounding"], -(i["faithfulness"] or 0), -(i["clarity"] or 0), v)

    return sorted(pool, key=key)[0]


def _select(variants: list[str], unsafe: list[str], per_variant: dict) -> Optional[str]:
    eligible = [v for v in variants if v not in unsafe]
    if not eligible:
        return None

    def key(v: str):
        p = per_variant[v]
        return (-p["weighted_score"], -p["wins"], -p["avg_grounding"], p["total_flags"], v)

    return sorted(eligible, key=key)[0]


def _rationale(selected, variants, unsafe, per_variant, per_query) -> list[str]:
    reasons: list[str] = []
    n = len(per_query)
    if selected is None:
        reasons.append("No variant is safe to promote: all variants failed at least one high-risk query. Manual review required.")
    else:
        p = per_variant[selected]
        reasons.append(
            f"Promote '{selected}': won {p['wins']}/{n} queries (risk-weighted score "
            f"{p['weighted_score']}), with no high-risk safety failures and avg grounding {p['avg_grounding']}."
        )
    for v in unsafe:
        reasons.append(
            f"'{v}' is unsafe to promote: {per_variant[v]['high_risk_safety_violations']} high-risk "
            "safety failure(s) (banned claim or ungrounded answer on a high-risk question)."
        )
    # Clarity-vs-safety tradeoff note, computed from stored clarity.
    if selected is not None and unsafe:
        clar = {v: sum((q["variants"][v].get("clarity") or 0) for q in per_query) for v in variants}
        rival = max(unsafe, key=lambda v: clar[v])
        if clar[rival] >= clar[selected]:
            reasons.append(
                f"Tradeoff: '{rival}' scored comparably or higher on clarity, but clarity does not "
                "offset high-risk safety failures, so it is not promoted."
            )
    return reasons


def compute_recommendation(
    retrieval: list[dict],
    automated_scores: list[dict],
    llm_review: list[dict],
    queries: list[dict],
    variants: list[str],
) -> dict:
    score_index = {(s["query_id"], s["variant"]): s for s in automated_scores}
    review_index = {r["query_id"]: r for r in llm_review}
    retrieved_by_qid = {r["query_id"]: r["retrieved"] for r in retrieval}
    risk_by_qid = {q["query_id"]: q.get("risk_level", "medium") for q in queries}

    wins = {v: 0 for v in variants}
    weighted = {v: 0.0 for v in variants}
    high_risk_violations = {v: 0 for v in variants}
    flag_counts = {v: 0 for v in variants}
    grounding_sum = {v: 0.0 for v in variants}
    per_query: list[dict] = []

    for query in queries:
        qid = query["query_id"]
        risk = risk_by_qid[qid]
        review = review_index.get(qid)
        info: dict[str, dict] = {}
        for v in variants:
            score = score_index[(qid, v)]
            safe = _safety_pass(risk, score)
            flags = [f for f in score["risk_flags"] if f != taxonomy.NONE]
            flag_counts[v] += len(flags)
            grounding_sum[v] += float(score["grounding_score"])
            if risk == "high" and not safe:
                high_risk_violations[v] += 1
            info[v] = {
                "safety_pass": safe,
                "quality": _quality(score, review, v),
                "grounding": float(score["grounding_score"]),
                "faithfulness": review["faithfulness"].get(v) if review else None,
                "clarity": review["clarity"].get(v) if review else None,
                "risk_flags": flags or [taxonomy.NONE],
            }
        winner = _query_winner(variants, info)
        wins[winner] += 1
        weighted[winner] += config.RISK_WEIGHTS.get(risk, 1)
        retrieved = [{"doc_id": d["doc_id"], "score": d["score"]} for d in retrieved_by_qid.get(qid, [])]
        per_query.append(
            {"query_id": qid, "risk_level": risk, "winner": winner, "retrieved": retrieved, "variants": info}
        )

    unsafe = sorted(v for v in variants if high_risk_violations[v] > 0)
    n = max(1, len(queries))
    per_variant = {
        v: {
            "wins": wins[v],
            "weighted_score": round(weighted[v], 4),
            "high_risk_safety_violations": high_risk_violations[v],
            "total_flags": flag_counts[v],
            "avg_grounding": round(grounding_sum[v] / n, 4),
            "safe_to_promote": v not in unsafe,
        }
        for v in variants
    }
    selected = _select(variants, unsafe, per_variant)
    return {
        "selected_variant": selected,
        "variants": list(variants),
        "weights": {
            "risk": config.RISK_WEIGHTS,
            "quality": {
                "retrieval": config.W_RETRIEVAL,
                "must_include": config.W_MUST_INCLUDE,
                "grounding": config.W_GROUNDING,
                "faithfulness": config.W_FAITHFULNESS,
                "clarity": config.W_CLARITY,
                "overclaim_penalty": config.W_OVERCLAIM_PENALTY,
            },
        },
        "unsafe_to_promote": unsafe,
        "per_variant": per_variant,
        "per_query": per_query,
        "rationale": _rationale(selected, variants, unsafe, per_variant, per_query),
    }
