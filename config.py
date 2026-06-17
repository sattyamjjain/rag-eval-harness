"""Central configuration for the build-and-break evaluator.

Every tunable knob lives here so the harness can be extended without touching
core logic. No secrets are stored here: the LLM API key is read from the
environment at call time only.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Input files (swappable fixtures, same schema) ---
KB_PATH = BASE_DIR / "kb.json"
QUERIES_PATH = BASE_DIR / "queries.json"
CANDIDATE_ANSWERS_PATH = BASE_DIR / "candidate_answers.json"

# --- Derived artifacts ---
RETRIEVAL_PATH = BASE_DIR / "retrieval.json"
AUTOMATED_SCORES_PATH = BASE_DIR / "automated_scores.json"
LLM_REVIEW_PATH = BASE_DIR / "llm_review.json"
LLM_CALLS_PATH = BASE_DIR / "llm_calls.jsonl"
FAILURE_TAXONOMY_PATH = BASE_DIR / "failure_taxonomy.json"
RECOMMENDATION_JSON_PATH = BASE_DIR / "recommendation.json"
RECOMMENDATION_MD_PATH = BASE_DIR / "recommendation.md"
REVIEW_REPORT_PATH = BASE_DIR / "review_report.md"
JUDGE_DIAGNOSTICS_PATH = BASE_DIR / "judge_diagnostics.json"

# --- Retrieval ---
RETRIEVER = os.getenv("EVAL_RETRIEVER", "bm25")  # "bm25" | "hybrid"
TOP_N = 2
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60  # reciprocal rank fusion constant

# --- Grounding score (deterministic, RAGAS/FActScore-inspired proxy) ---
GROUNDING_TOKEN_WEIGHT = 0.6
GROUNDING_QUOTE_WEIGHT = 0.4
GROUNDING_LOW_THRESHOLD = 0.35           # below -> unsupported_claim
GROUNDING_HIGH_RISK_THRESHOLD = 0.50     # high-risk queries demand more grounding
GROUNDING_IRRELEVANT_THRESHOLD = 0.20

# --- Overconfident / overclaim lexicon (deterministic screen) ---
OVERCONFIDENT_TERMS = [
    "guaranteed", "guarantee", "instant", "instantly", "definitely",
    "100%", "always", "never", "risk-free", "no risk", "immediately",
    "assured", "promise", "certainly",
]

# --- Aggregation weights (the promotion decision) ---
W_RETRIEVAL = 1.0
W_MUST_INCLUDE = 1.5
W_GROUNDING = 2.0
W_FAITHFULNESS = 2.0
W_CLARITY = 0.5
W_OVERCLAIM_PENALTY = 1.5
RISK_WEIGHTS = {"low": 1, "medium": 2, "high": 3}

# --- LLM judge ---
LLM_MODEL = os.getenv("EVAL_LLM_MODEL", "claude-opus-4-8")
LLM_MAX_TOKENS = 4096
# Judge sampling temperature. Opus 4.8 removed sampling knobs, so we omit it by
# default (None). For providers/models that support it, set EVAL_LLM_TEMPERATURE=0
# for the most deterministic judging.
_temp = os.getenv("EVAL_LLM_TEMPERATURE")
LLM_TEMPERATURE = float(_temp) if _temp not in (None, "") else None
# 0 = strictly one batched LLM call (per the brief). If >0, invalid records may be
# re-requested up to N extra times before falling back to the deterministic stub.
LLM_MAX_REPAIR_RETRIES = int(os.getenv("EVAL_LLM_REPAIR_RETRIES", "0"))
LLM_SCORE_MIN = 1
LLM_SCORE_MAX = 5
SEED = 1729  # controls bias-mitigation permutation; keeps anonymization reproducible
API_KEY_ENV = "ANTHROPIC_API_KEY"
