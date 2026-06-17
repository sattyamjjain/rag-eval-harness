# build-and-break — replayable RAG answer evaluator

A small, production-minded offline harness that evaluates two (or more) prompt
strategies for retrieval-augmented QA and recommends which one to promote.
**Deterministic safeguards make the decision; one bounded LLM call only advises.**
It runs end-to-end **with or without** an API key.

See [`PLAN.md`](PLAN.md) for the full architecture and the 2026 research it draws on.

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
