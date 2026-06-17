#!/usr/bin/env python3
"""Validation gate: prove the run is well-formed and reproducible.

Exit code is 0 only if every check passes. The final check re-derives the
recommendation from the stored artifacts and asserts it equals the stored
recommendation.json -- the real meaning of "reproducible from stored outputs".
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from evaluator import io_utils
from evaluator.aggregate import compute_recommendation
from evaluator.schemas import AutomatedScore, LLMQueryReview, RetrievalRecord, TaxonomyRecord


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passed = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.passed += 1
            print(f"  PASS  {name}")
        else:
            self.failures.append(name)
            print(f"  FAIL  {name}: {detail}")


def _canon(data) -> str:
    return json.dumps(data, sort_keys=True)


def main() -> int:
    checker = Checker()

    required = [
        config.KB_PATH, config.QUERIES_PATH, config.CANDIDATE_ANSWERS_PATH,
        config.RETRIEVAL_PATH, config.AUTOMATED_SCORES_PATH, config.LLM_REVIEW_PATH,
        config.LLM_CALLS_PATH, config.FAILURE_TAXONOMY_PATH,
        config.RECOMMENDATION_JSON_PATH, config.RECOMMENDATION_MD_PATH,
    ]
    for path in required:
        checker.check(f"exists: {path.name}", path.exists(), "missing artifact")
    if checker.failures:
        return _summary(checker)

    try:
        kb, queries, candidates, variants = io_utils.load_inputs()
        retrieval = io_utils.load_json(config.RETRIEVAL_PATH)
        scores = io_utils.load_json(config.AUTOMATED_SCORES_PATH)
        reviews = io_utils.load_json(config.LLM_REVIEW_PATH)
        taxonomy_recs = io_utils.load_json(config.FAILURE_TAXONOMY_PATH)
        rec = io_utils.load_json(config.RECOMMENDATION_JSON_PATH)
        checker.check("inputs + artifacts parse as JSON", True)
    except Exception as exc:  # noqa: BLE001 - single boundary report
        checker.check("inputs + artifacts parse as JSON", False, str(exc))
        return _summary(checker)

    try:
        [RetrievalRecord(**r) for r in retrieval]
        [AutomatedScore(**s) for s in scores]
        [LLMQueryReview(**r) for r in reviews]
        [TaxonomyRecord(**t) for t in taxonomy_recs]
        checker.check("artifacts match Pydantic schemas", True)
    except Exception as exc:  # noqa: BLE001
        checker.check("artifacts match Pydantic schemas", False, str(exc))

    qids = [q.query_id for q in queries]
    vset = set(variants)

    score_keys = {(s["query_id"], s["variant"]) for s in scores}
    expected = {(q, v) for q in qids for v in variants}
    checker.check("all queries x variants scored", score_keys == expected, f"missing {expected - score_keys}")

    tax_keys = {(t["query_id"], t["variant"]) for t in taxonomy_recs}
    checker.check("failure taxonomy covers all queries x variants", tax_keys == expected, f"missing {expected - tax_keys}")

    ret_by_qid = {r["query_id"]: r["retrieved"] for r in retrieval}
    top_ok = set(ret_by_qid) == set(qids) and all(len(v) == config.TOP_N for v in ret_by_qid.values())
    checker.check(f"retrieval has top-{config.TOP_N} per query", top_ok)
    order_ok = all(
        all(isinstance(d["score"], (int, float)) for d in docs)
        and [d["score"] for d in docs] == sorted((d["score"] for d in docs), reverse=True)
        for docs in ret_by_qid.values()
    )
    checker.check("retrieval scores numeric & descending", order_ok)

    checker.check("llm review covers all queries", {r["query_id"] for r in reviews} == set(qids))
    llm_ok, detail = True, ""
    for r in reviews:
        if r["winner"] not in vset:
            llm_ok, detail = False, f"winner {r['winner']!r} not a known variant"
        for field in ("faithfulness", "clarity"):
            if set(r[field]) != vset:
                llm_ok, detail = False, f"{field} keys != variants ({r['query_id']})"
            elif not all(1 <= int(x) <= 5 for x in r[field].values()):
                llm_ok, detail = False, f"{field} score out of 1..5 ({r['query_id']})"
        if set(r["overclaim_flags"]) != vset:
            llm_ok, detail = False, f"overclaim keys != variants ({r['query_id']})"
    checker.check("llm review values valid (variants + 1..5 scores)", llm_ok, detail)

    queries_d = [q.model_dump() for q in queries]
    recomputed = compute_recommendation(retrieval, scores, reviews, queries_d, variants)
    checker.check(
        "recommendation reproducible from stored outputs",
        _canon(recomputed) == _canon(rec),
        "recomputed recommendation != stored recommendation.json",
    )
    return _summary(checker)


def _summary(checker: Checker) -> int:
    print()
    if checker.failures:
        print(f"VALIDATION FAILED: {len(checker.failures)} check(s) failed -> {checker.failures}")
        return 1
    print(f"VALIDATION PASSED: {checker.passed} checks OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
