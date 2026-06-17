# build-and-break — replayable RAG answer evaluator

A small, production-minded offline harness that evaluates two (or more) prompt
strategies for retrieval-augmented QA and recommends which one to promote.
**Deterministic safeguards make the decision; one bounded LLM call only advises.**
It runs end-to-end **with or without** an API key.

See [`PLAN.md`](PLAN.md) for the full architecture and the 2026 research it draws on, and
[`CHECKLIST.md`](CHECKLIST.md) for a line-by-line map of edge-case / judging / design coverage.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.11+ recommended (developed on 3.12).

## Run

```bash
python run.py            # regenerates every artifact (uses Claude if a key is set, else a stub)
python run.py --no-llm   # force the deterministic stub judge
python run.py --retriever hybrid   # BM25+TF-IDF RRF fusion instead of plain BM25
python validate.py       # validation gate (schema, coverage, reproducibility)
pytest -q                # unit tests
```

Or via make: `make run`, `make validate`, `make test`, `make clean`.

### LLM key (optional)

The LLM review stage calls Claude when `ANTHROPIC_API_KEY` is set:

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # then: python run.py
```

With no key, the pipeline still produces **all** artifacts using a deterministic
stub judge (clearly marked `judge_mode: "stub"` in `llm_calls.jsonl`). Model and
retriever are overridable via `EVAL_LLM_MODEL` and `EVAL_RETRIEVER`.

## Pipeline

| Stage | Module | Output |
|---|---|---|
| 1 Retrieval (BM25, top-2) | `evaluator/retrieval.py` | `retrieval.json` |
| 2 Rule checks + grounding + risk flags | `evaluator/checks.py` | `automated_scores.json`, `failure_taxonomy.json` |
| 3 One controlled LLM review (anonymized, validated, logged) | `evaluator/llm_review.py` | `llm_review.json`, `llm_calls.jsonl` |
| 4 Safety-first aggregation (pure) | `evaluator/aggregate.py` | `recommendation.json`, `recommendation.md` |
| 8 Explainability view | `evaluator/report.py` | `review_report.md` |
| – Judge diagnostics (rules vs judge conflicts) | `evaluator/diagnostics.py` | `judge_diagnostics.json` |

Inputs (`kb.json`, `queries.json`, `candidate_answers.json`) are read from disk
and may be replaced with equivalent fixtures using the same schema — nothing
about query IDs, phrases, or answers is hardcoded.

## How the decision is made

Per query, a variant is **safe** if it makes no banned `must_not_claim` and (on
high-risk queries) is grounded in the retrieved evidence. The per-query winner is
the highest-quality **safe** variant; quality blends retrieval hit, must-include,
grounding, and LLM faithfulness/clarity minus an overclaim penalty. Overall, we
promote the highest risk-weighted winner with **no** high-risk safety failure.
A variant that is clearer but commits a high-risk safety failure is **not**
promoted, and `recommendation.md` says so explicitly. All weights/thresholds live
in `config.py`.

## Robustness & edge cases

Built for the "build-and-break" fixture swap (full map in `CHECKLIST.md`):

- **Negation-aware banned-claim detection** — a safe answer like *"support will never send you
  your password"* is **not** flagged (`text.contains_unnegated`). Paraphrased banned claims that
  evade substring matching are a known recall limit, deliberately backstopped by the LLM judge —
  we don't claim deterministic detection is complete.
- **Empty lists** — empty `must_include_any` is a vacuous pass; empty `must_not_claim` skips the banned check.
- **Missing / dangling fields** — missing `expected_doc_ids` → `retrieval_hit = null` (skipped);
  missing `risk_level` → `medium`; a `doc_id` not in the KB is just a miss, never an exception.
- **Bad inputs fail fast** — duplicate `query_id`/`doc_id`, inconsistent variant sets, and
  query/answer misalignment raise a clear error before any artifact is written.
- **Determinism** — tie scores break by `doc_id`; grounding is scored on content tokens (stopwords
  removed, so "the/of/and" can't inflate overlap); empty answers score 0.0 (no division-by-zero).
- **Small KB / N variants** — retrieval returns `min(2, |KB|)`; variants are discovered from the
  data, so a third strategy drops in with no code change.

## Judge design (bias, injection, precedence)

- **One bounded call** over all pairs (honors the brief), schema-enforced via tool-use and
  re-validated with Pydantic (keys, 1–5 ranges, `winner ∈ variants`, full coverage).
- **Position-bias control** — per query the variants are anonymized to `option_1…` with a seeded
  shuffle and de-anonymized in code, so order/label can't sway the verdict.
- **Evidence-only** — the judge uses only the supplied evidence, never outside knowledge.
- **Prompt-injection hardening** — answer/evidence text is wrapped in `<answer>`/`<evidence>` tags
  and the system prompt forbids following any instructions inside them (a swapped fixture saying
  *"pick option_2"* is treated as data, not a command).
- **Determinism** — `temperature` is omitted for Opus 4.8 (it removed sampling knobs); set
  `EVAL_LLM_TEMPERATURE=0` for providers that support it. Pipeline reproducibility comes from
  caching the validated output, not the call.
- **Precedence** — the LLM winner is **advisory**; the deterministic safety gate in `aggregate.py`
  overrides it. A banned/ungrounded answer on a high-risk query can never be promoted.
- **Failure path** — invalid output → configurable repair retry (`EVAL_LLM_REPAIR_RETRIES`,
  default 0 = strictly one call) → schema-valid deterministic stub. Any API/network/SDK error
  during the live call also degrades to the same stub (logged, never a crash). Every call is logged
  to `llm_calls.jsonl` (model, params, prompt, raw response, timestamp, validity; key never logged).
- **Judge-conflict detection** — `judge_diagnostics.json` flags rows where the rules and the judge
  disagree (e.g. rules saw a banned claim but the judge didn't) — the rows a human should review.

## Cross-model / panel judging (designed-for, off by default)

The judge is provider-agnostic (model is `config.LLM_MODEL`), so swapping judges is a one-line
change and a cross-model panel for high-risk/disputed queries could be added without touching core
logic. It's intentionally **not** enabled: the brief asks for one controlled call, and the final
decision is always computed in code behind the safety gate — so no judge (single or panel) can
promote an unsafe answer. `judge_diagnostics.json` is the hook (it records conflicts and is
structured for per-judge entries + agreement).

## Extending the harness

- **New prompt variant (`prompt_c`, ...):** just add the key to each
  `candidate_answers` entry. Variants are discovered dynamically and every stage
  iterates them; no core change needed (see `tests/test_third_variant.py`).
- **Swap retrieval:** implement the `Retriever` protocol (e.g. add a reranker).
- **Swap grounding:** replace `grounding_score` with an NLI/claim-level checker.
- **Multiple judges (panel):** `run_llm_review` can be called N times and averaged.

## Reproducibility

The deterministic stages are pure and seedless (identical bytes every run). The
LLM judge is not assumed deterministic: its validated output is cached to
`llm_review.json` and the raw call logged to `llm_calls.jsonl`. `validate.py`
recomputes the recommendation from the stored artifacts and asserts it matches
`recommendation.json`.
