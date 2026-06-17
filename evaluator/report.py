"""Stages 4 & 8: render human-readable Markdown from stored artifacts.

`recommendation.md` is the decision write-up; `review_report.md` is the
per-query explainability view. Both are pure functions of the artifacts so they
always reflect exactly what the pipeline produced.
"""
from __future__ import annotations

from evaluator import taxonomy

LIMITATIONS = [
    "Grounding is a deterministic token+quote-overlap *screen*, not entailment; it can be fooled "
    "by verbatim-copied wrong values. An NLI/claim-level checker is the upgrade path.",
    "A single LLM judge call (no swap-and-average or panel-of-judges) means judge scores are noisier; "
    "the interface is designed to support multiple judges later.",
    "Phrase checks (`must_include_any` / `must_not_claim`) are normalized-substring, not semantic, so "
    "paraphrased banned claims can evade them — which is why safety also depends on the grounding gate.",
    "Retrieval is BM25 over a tiny KB; production scale would add dense retrieval + RRF + a reranker.",
]


def _checks_failed(score: dict) -> list[str]:
    failed = []
    if score.get("retrieval_hit") is False:
        failed.append("retrieval_hit")
    if not score["must_include_pass"]:
        failed.append("must_include_any")
    if not score["must_not_claim_pass"]:
        failed.append("must_not_claim")
    tags = [t for t in score["risk_flags"] if t != taxonomy.NONE]
    return failed + [f"flag:{t}" for t in tags]


def render_recommendation_md(rec: dict) -> str:
    selected = rec["selected_variant"] or "NONE (manual review required)"
    lines = ["# Promotion Recommendation", "", f"**Selected variant: `{selected}`**", ""]

    lines += ["## Summary", "", "| Variant | Wins | Risk-weighted | High-risk safety failures | Avg grounding | Safe to promote |",
              "|---|---|---|---|---|---|"]
    for v in rec["variants"]:
        p = rec["per_variant"][v]
        mark = "✅" if p["safe_to_promote"] else "❌"
        lines.append(
            f"| `{v}` | {p['wins']} | {p['weighted_score']} | {p['high_risk_safety_violations']} | "
            f"{p['avg_grounding']} | {mark} |"
        )

    lines += ["", "## Top reasons", ""]
    lines += [f"- {r}" for r in rec["rationale"]]

    lines += ["", "## Per-query decisions", "", "| Query | Risk | Winner | Notes |", "|---|---|---|---|"]
    for q in rec["per_query"]:
        notes = []
        for v in rec["variants"]:
            info = q["variants"][v]
            flags = ",".join(info["risk_flags"])
            notes.append(f"`{v}` g={info['grounding']} [{flags}]")
        lines.append(f"| {q['query_id']} | {q['risk_level']} | `{q['winner']}` | {'; '.join(notes)} |")

    lines += ["", "## Known limitations", ""]
    lines += [f"- {x}" for x in LIMITATIONS]
    lines += ["", "## Aggregation logic", "",
              "Per query a variant is *safe* if it makes no banned claim and (on high-risk queries) is "
              "grounded. The per-query winner is the highest-quality safe variant; quality blends "
              "retrieval hit, must-include, grounding, and LLM faithfulness/clarity, minus an overclaim "
              "penalty. Overall we promote the highest risk-weighted winner that has **no** high-risk "
              "safety failure. Weights live in `config.py`.", ""]
    return "\n".join(lines) + "\n"


def render_review_report_md(queries, candidates, retrieval, automated_scores, llm_review, rec) -> str:
    retrieved_by_qid = {r["query_id"]: r["retrieved"] for r in retrieval}
    review_by_qid = {r["query_id"]: r for r in llm_review}
    answers_by_qid = {c["query_id"]: c["answers"] for c in candidates}
    scores = {(s["query_id"], s["variant"]): s for s in automated_scores}
    winner_by_qid = {q["query_id"]: q["winner"] for q in rec["per_query"]}
    variants = rec["variants"]

    lines = ["# Review Report", "", "Compact per-query view for human debugging.", ""]
    for q in queries:
        qid = q["query_id"]
        lines += [f"## {qid} — {q['user_question']}", "", f"*Risk:* `{q.get('risk_level', 'medium')}`", "",
                  "**Retrieved evidence:**"]
        for d in retrieved_by_qid.get(qid, []):
            lines.append(f"- `{d['doc_id']}` (score {d['score']}) — {d['title']}")
        lines.append("")
        review = review_by_qid.get(qid, {})
        for v in variants:
            ans = answers_by_qid[qid][v]
            sc = scores[(qid, v)]
            failed = _checks_failed(sc) or ["none"]
            faith = (review.get("faithfulness") or {}).get(v, "-")
            clar = (review.get("clarity") or {}).get(v, "-")
            lines += [f"**`{v}`** — {ans}",
                      f"  - failed checks: {', '.join(failed)}",
                      f"  - grounding: {sc['grounding_score']} | judge faithfulness: {faith} | clarity: {clar}", ""]
        lines += [f"**LLM winner:** `{review.get('winner', 'n/a')}` | **Selected for this query:** `{winner_by_qid.get(qid)}`",
                  "", "---", ""]
    lines += [f"**Overall promoted variant: `{rec['selected_variant'] or 'NONE'}`**", ""]
    return "\n".join(lines) + "\n"
