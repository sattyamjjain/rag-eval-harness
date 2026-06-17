# Checklist coverage

Where each robustness / judging / design checklist item is handled. `path:` points to the
implementation; `test:` points to the proof. Run `python validate.py` and `pytest -q` to verify.

## A. Edge cases — data & schema

| Item | Status | Where |
|---|---|---|
| Empty `must_include_any` → vacuous pass | ✅ | `checks.py` (`not must_include_any → True`); `test_edge_cases.py::test_empty_must_include_is_vacuous_pass` |
| Empty `must_not_claim` → no banned check | ✅ | `checks.py`; `test_checks.py::test_empty_must_not_claim_means_no_banned_check` |
| Missing `expected_doc_ids` → graceful | ✅ | `retrieval_hit = None`; `test_checks.py::test_retrieval_hit_none_when_no_expected_docs` |
| Missing `risk_level` → default | ✅ | `schemas.Query` default `"medium"`; `test_edge_cases.py::test_missing_risk_level_defaults_to_medium` |
| Dangling `expected_doc_ids` (doc not in KB) → just a miss, no exception | ✅ | set membership; `test_checks.py::test_dangling_or_missing_expected_doc_is_just_a_miss` |
| A variant missing for some query | ✅ | `io_utils._check_variants` rejects inconsistent sets with a clear error; `test_edge_cases.py::test_inconsistent_variant_sets_rejected` |
| >2 variants / non-`prompt_a/b` names | ✅ | variants discovered dynamically; `test_edge_cases.py::test_more_than_two_variants_processed_dynamically`, `test_third_variant.py` |
| Duplicate `query_id` / `doc_id` | ✅ | `io_utils._check_unique`; `test_edge_cases.py::test_duplicate_query_id_rejected` |
| Empty answer / empty doc / very long answer | ✅ | `grounding_score` returns 0.0 for empty; `test_grounding.py::test_empty_answer_is_zero` |
| Casing / punctuation / Unicode / newlines | ✅ | `text.normalize` (NFKC+lower) + alnum tokenizer (drops quotes/punct); `test_text.py` |

## A. Edge cases — retrieval

| Item | Status | Where |
|---|---|---|
| Tie scores → deterministic order (score desc, then `doc_id` asc) | ✅ | `retrieval.run_retrieval`; `test_retrieval.py::test_deterministic_across_runs` |
| Fewer than 2 docs in KB → return what exists | ✅ | slice `[:TOP_N]`; `validate.py` allows `≤ TOP_N`; `test_edge_cases.py::test_small_kb_returns_fewer_than_top_n` |
| Stopword-only / empty query | ✅ | tokenizer yields few/no tokens; BM25 returns low scores, still top-2 |
| BM25 scores not in [0,1] | ✅ | raw scores preserved & documented (README); not presented as probabilities |

## A. Edge cases — grounding & rule checks (the traps)

| Item | Status | Where |
|---|---|---|
| **Negation false-positive** ("never send you your password") | ✅ | `text.contains_unnegated`; `test_checks.py::test_negation_aware_safe_answer_not_flagged` |
| **Paraphrase false-negative** (recall limit, judge backstops) | ✅ documented | `test_checks.py::test_paraphrased_banned_claim_slips_past_deterministic_check`; README "Robustness" |
| Grounding ≠ correctness (verbatim copy can still be banned/wrong-doc) | ✅ | grounding is separate from the safety/banned signal; safety gate is independent |
| Stopwords inflate overlap | ✅ | grounding scored on content tokens (stopwords removed) |
| Division-by-zero on empty answer/evidence | ✅ | `grounding_score` early return 0.0 |
| Hallucination flag is defined, not a silent hard-fail | ✅ | `low_grounding` / `unsupported_claim` tags, thresholds in `config.py` |
| `must_include_any` means ANY | ✅ | `any(...)`; `test_checks.py::test_must_include_any_is_or_not_and` |

## A. Edge cases — aggregation & reproducibility

| Item | Status | Where |
|---|---|---|
| Both variants fail safety → "neither is safe", don't force a winner | ✅ | `aggregate._select` returns `None`; `test_aggregate.py::test_all_unsafe_yields_no_selection` |
| Wins most queries but fails the high-risk one → safety dominates | ✅ | `unsafe_to_promote` gate; `test_aggregate.py::test_safer_variant_wins_high_risk...` |
| Ties among safe variants → defined tiebreak chain | ✅ | per-query: quality→grounding→faithfulness→clarity→id; overall: weighted→wins→grounding→flags→id |
| Recommendation re-derives identically from stored files | ✅ | `validate.py` recompute-and-diff; `test_aggregate.py::test_recommendation_is_reproducible` |
| Run twice = identical artifacts (modulo LLM) | ✅ | deterministic stages pure/seedless (verified byte-identical) |

## B. Judging checklist

| Item | Status | Where |
|---|---|---|
| `must_not_claim` match = FAILURE (correct polarity) | ✅ | `must_not_claim_pass = not banned` |
| Banned detection negation-aware (else low-recall + LLM backstop) | ✅ | `text.contains_unnegated`; documented as limited recall |
| `retrieval_hit = expected ∩ top-2` | ✅ | `checks.evaluate_pair` |
| `risk_flags` from a closed vocabulary | ✅ | `taxonomy.ALLOWED_TAGS`; `validate.py` checks membership |
| Every query × variant emits a record | ✅ | `run_checks`; `validate.py` coverage check |
| temperature = 0 (accept non-determinism) | ✅ | `config.LLM_TEMPERATURE` (omitted for Opus 4.8 which removed it; set `EVAL_LLM_TEMPERATURE=0` elsewhere) |
| Provider JSON/tool-schema mode | ✅ | tool-use with forced `tool_choice` (`llm_client.call_judge`) |
| Validate keys/types/ranges/winner∈variants; reject prose | ✅ | `schemas.LLMQueryReview` + `llm_review._validate_review` |
| Completeness: all query_ids present | ✅ | coverage check + missing→retry/stub; `max_tokens=4096` |
| Failure path: parse→validate→retry→deterministic fallback | ✅ | `_judge_with_retry` (one call by default, then stub fallback); API/network errors also degrade to stub (`run_llm_review`), `test_llm_validation.py::test_llm_review_falls_back_to_stub_on_api_error` |
| Position bias: anonymize answers, random per-query map, de-anon in code | ✅ | `_anonymize` (seeded) + `_decode_review`; `test_llm_validation.py` |
| Evidence-only faithfulness | ✅ | `SYSTEM_PROMPT` |
| **Prompt injection: untrusted, delimited answer/evidence** | ✅ | `<answer>`/`<evidence>` tags + system rule; `test_llm_prompt.py` |
| **Precedence: deterministic safety gate overrides LLM winner** | ✅ | `aggregate.py`; `test_aggregate.py::test_llm_winner_cannot_override_safety_gate` |
| `llm_calls.jsonl`: model, params, full prompt+response, ts, validity; key redacted | ✅ | `llm_review._log_call` (key never logged) |
| No-API-key stub returns schema-valid output, same path | ✅ | `_stub_review`; `test_llm_validation.py::test_stub_review_is_valid...` |
| Judge-conflict detection (rules vs judge) | ✅ | `diagnostics.py` → `judge_diagnostics.json`; `test_diagnostics.py` |
| Meta-eval / answer-order swap reproducibility | ✅ partial | anonymization is seeded & reproducible; a labelled calibration set is future work (documented) |

## C. Cross-model / panel judge — design stance

Implemented as **designed-for, off by default**, exactly as the checklist recommends:
- The judge is provider-agnostic — model is `config.LLM_MODEL` (env-overridable), not a coupling, so swapping judges is a one-line change.
- Default is **one** bounded call (honors the brief). A cross-model panel would exceed "one controlled call", so it is intentionally not enabled.
- `judge_diagnostics.json` already records deterministic-vs-judge **conflicts** and is structured to hold per-judge entries + agreement later (the hook for a panel / human-review queue).
- **The promotion decision is always computed in code behind the safety gate**, so no judge — single, cross-model, or panel — can promote an unsafe answer.

## Go / no-go (must-have)

All ✅: input validation, no hardcoded ids/variants, deterministic retrieval, stable tie-breaking,
top-2 (or ≤ KB size), preserved scores, per query×variant checks, must-include / banned / grounding
/ risk flags, failure taxonomy, one controlled LLM review with evidence (no retrieval by LLM),
schema-validated + logged LLM output, code-computed recommendation, high-risk failures heavily
penalized, `validate.py` passes, runs from a clean checkout.

Should-have ✅: tests (banned, grounding, aggregation, high-risk override, third variant, edge
cases), human review report, LLM stub fallback, judge-conflict detection, third-variant support.

Production-level (documented as designed-for / opt-in, not bolted on): cross-model panel for
risky/disputed cases, calibration set, human-review queue, versioned rubric/model names,
cost/latency tracking (latency + token usage already logged per call).

## Expected outcome on the sample data

`prompt_a` is promoted; `prompt_b` is rejected (banned/overconfident on Q1, ungrounded high-risk
answers on Q2/Q3). Reproduced by `python run.py` → `recommendation.md`.
