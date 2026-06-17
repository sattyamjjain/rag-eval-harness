#!/usr/bin/env python3
"""Run the full build-and-break evaluation pipeline, regenerating all artifacts.

Usage:
    python run.py [--retriever bm25|hybrid] [--no-llm]

Deterministic stages always run. The LLM review stage uses Claude when
ANTHROPIC_API_KEY is set, otherwise a deterministic stub (pass --no-llm to force
the stub even when a key is present).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from evaluator import io_utils
from evaluator.aggregate import compute_recommendation
from evaluator.checks import run_checks
from evaluator.diagnostics import compute_diagnostics
from evaluator.llm_review import run_llm_review
from evaluator.report import render_recommendation_md, render_review_report_md
from evaluator.retrieval import build_retriever, run_retrieval


def _dump(models) -> list[dict]:
    return [m.model_dump() for m in models]


def _write_text(path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main() -> int:
    parser = argparse.ArgumentParser(description="build-and-break evaluator")
    parser.add_argument("--retriever", choices=["bm25", "hybrid"], default=None)
    parser.add_argument("--no-llm", action="store_true", help="force the deterministic stub judge")
    args = parser.parse_args()

    try:
        kb, queries, candidates, variants = io_utils.load_inputs()
    except io_utils.InputError as exc:
        print(f"[run] input error: {exc}", file=sys.stderr)
        return 1

    print(f"[run] {len(queries)} queries; variants={variants}")

    # Stage 1 -- deterministic retrieval
    retriever = build_retriever(kb, args.retriever)
    retrieval = run_retrieval(kb, queries, retriever)
    io_utils.save_json(config.RETRIEVAL_PATH, _dump(retrieval))

    # Stage 2 -- rule checks + failure taxonomy
    scores, taxonomy_records = run_checks(queries, candidates, retrieval)
    io_utils.save_json(config.AUTOMATED_SCORES_PATH, _dump(scores))
    io_utils.save_json(config.FAILURE_TAXONOMY_PATH, _dump(taxonomy_records))

    # Stage 3 -- one controlled LLM review (live or deterministic stub)
    reviews = run_llm_review(queries, candidates, retrieval, scores, variants, force_stub=args.no_llm)
    io_utils.save_json(config.LLM_REVIEW_PATH, reviews)
    live = not args.no_llm and os.getenv(config.API_KEY_ENV) is not None
    print(f"[run] llm review mode: {'live' if live else 'stub'}")

    # Stage 4 -- aggregation/recommendation (pure, from JSON-native artifacts)
    retrieval_d, scores_d, queries_d = _dump(retrieval), _dump(scores), _dump(queries)
    candidates_d = _dump(candidates)
    rec = compute_recommendation(retrieval_d, scores_d, reviews, queries_d, variants)
    io_utils.save_json(config.RECOMMENDATION_JSON_PATH, rec)
    _write_text(config.RECOMMENDATION_MD_PATH, render_recommendation_md(rec))

    # Judge diagnostics: deterministic-vs-LLM conflicts (reproducible; advisory only)
    diagnostics = compute_diagnostics(scores_d, reviews)
    io_utils.save_json(config.JUDGE_DIAGNOSTICS_PATH, diagnostics)

    # Stage 8 -- explainability report
    _write_text(
        config.REVIEW_REPORT_PATH,
        render_review_report_md(queries_d, candidates_d, retrieval_d, scores_d, reviews, rec),
    )

    print(f"[run] selected_variant={rec['selected_variant']!r}; unsafe_to_promote={rec['unsafe_to_promote']}")
    print("[run] done -- all artifacts regenerated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
