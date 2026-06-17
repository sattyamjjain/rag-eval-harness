# build-and-break — Architecture & Implementation Plan

> A small, **replayable, production-minded** offline evaluator for retrieval-augmented QA that
> picks which prompt strategy to promote. Deterministic safeguards do the gating; **one** bounded
> LLM judgment call advises. Runs end-to-end **with or without** an API key.

Status: **PLAN — awaiting review.** No harness code is written yet. This document is the contract we build to.

---

## 1. Problem in one paragraph

We are given a local KB (`kb.json`), user questions with answer constraints (`queries.json`), and
answers from two prompt variants (`candidate_answers.json`). We must (1) retrieve evidence
deterministically, (2) score answers with deterministic rule checks **and** one controlled LLM
review, (3) detect safety/grounding failures, and (4) compute — **in code** — a recommendation for
which prompt variant to promote. The grader runs `python run.py` from a clean checkout and may swap
the inputs for equivalent fixtures with the same schema. Therefore: **no hardcoded query IDs,
phrases, or answers**; everything is read from disk and computed.

---

## 2. Design philosophy (why this shape)

Three principles drive every decision below:

1. **Deterministic safeguards gate; the LLM advises.** This mirrors the 2026 consensus in
   eval-driven development: combine deterministic assertions with LLM-as-judge, but let *code* make
   the final call ([promptfoo](https://www.promptfoo.dev/docs/intro/), [DeepEval](https://atlan.com/know/llm-evaluation-frameworks-compared/)). The promotion decision is a pure function of stored files — never the LLM's verdict alone (also a hard problem constraint).
2. **Reproducibility = the recommendation is recomputable from disk.** Frontier models are not
   bit-reproducible (Opus 4.8 removed `temperature`/sampling knobs; single-judge scores are
   statistically unstable per the [RAND 2026 finding](https://www.adaline.ai/blog/llm-as-a-judge-reliability-bias)). So we do **not** pretend the judge is deterministic. We cache its *validated* output to `llm_review.json`, log the raw call to `llm_calls.jsonl`, and make `validate.py` re-derive the recommendation from stored artifacts.
3. **Right-sized for a 5-doc, offline, bounded task.** The 2026 production retrieval stack is
   BM25 + dense + RRF + cross-encoder rerank ([Digital Applied](https://www.digitalapplied.com/blog/hybrid-search-bm25-vector-reranking-reference-2026), [BM25→Corrective RAG benchmark](https://arxiv.org/html/2604.01733v1)). For 5 short policy snippets with a "deterministic, local, no web calls" mandate, neural retrieval/reranking adds nondeterminism, model downloads, and latency for ~zero recall gain. We therefore ship **BM25 as the deterministic default** and provide a **fully-deterministic hybrid path (BM25 + TF-IDF fused by Reciprocal Rank Fusion)** behind a config flag to demonstrate the production pattern without breaking determinism. Neural rerank is documented as the scale-out path, not implemented.

---

## 3. Research → design decisions (2026)

| Area | What the current literature says | What we do here (and why) |
|---|---|---|
| **Retrieval** | Hybrid BM25+dense+RRF+rerank wins at scale; sparse/dense fail *complementarily*; reranking is the biggest single lift but needs a cross-encoder model. | **BM25Okapi default** (deterministic, interpretable scores, matches the spec's "simple local approach"). Optional **deterministic hybrid** (BM25 ⊕ TF-IDF via **RRF**) shows the 2026 fusion pattern with zero neural deps. Pluggable `Retriever` interface so a reranker can drop in later. |
| **Grounding / faithfulness** | RAGAS faithfulness = decompose answer into claims, verify each against context. SOTA detection uses **NLI entailment** (DeBERTa-mnli), SelfCheckGPT, FActScore. Token-overlap is a *weak* signal — 2026 work documents that verbatim-copied wrong numbers and extractive spans **pass** overlap/NLI ([Geometric Taxonomy of Hallucination](https://arxiv.org/html/2602.13224v3), [EdinburghNLP list](https://github.com/EdinburghNLP/awesome-hallucination-detection)). | **Deterministic FActScore-style proxy**: split answer into claims, score each by **token-precision + phrase (bigram) quote overlap** against retrieved evidence; aggregate to `grounding_score`. We treat it as a **screen, not truth**, and gate high-risk promotion on *multiple* signals (never grounding alone). `GroundingScorer` is an interface so an NLI model can replace the proxy later. |
| **LLM-as-judge** | Position/verbosity/self-enhancement bias is severe (frontier models >50% error on bias benchmarks). Mitigations: **swap-and-average**, **label anonymization**, **panel-of-judges (PoLL)**, rubric/criterion scoring with chain-of-thought, structured output ([Survey 2411.15594](https://arxiv.org/html/2411.15594v6), [Judging the Judges 2406.07791](https://arxiv.org/abs/2406.07791), [CyclicJudge 2603.01865](https://arxiv.org/pdf/2603.01865)). | The spec mandates **one** call. Within that single call we apply **per-query label anonymization + seeded order randomization** to neutralize position/label bias — the strongest mitigation that fits one call. Criterion-level scoring (faithfulness, clarity, overclaim) + justification, **structured output enforced + Pydantic-validated**. Swap-and-average and panel-of-judges are *designed-for* (the judge interface is N-callable) but disabled to honor the one-call budget — documented as a tradeoff. |
| **Structured output** | Enforce schema at generation, then **validate with Pydantic** and auto-retry; a schema-valid response can still hold out-of-range values. | `messages.parse()` with `output_config.format` + **Pydantic re-validation**, range-clamping, coverage check, **one repair retry**, then graceful stub fallback for any invalid record. |
| **Eval-driven dev** | Evals are the new unit tests; combine deterministic asserts + judge; wire to CI ([promptfoo guide](https://www.promptfoo.dev/docs/intro/)). | Bespoke harness (the spec wants us to *implement* retrieval/checks/validation transparently, which a YAML tool would hide), but built on those principles: `validate.py` is the CI gate; pytest covers the core logic. |

---

## 4. Repository layout

```
build-and-break/
├── README.md                 # setup + how to run (≤ 1 screen)
├── PLAN.md                   # this document
├── requirements.txt          # anthropic, pydantic, rank_bm25, scikit-learn, numpy, pytest
├── Makefile                  # make run | validate | test | clean
├── run.py                    # orchestrator: regenerates every derived artifact
├── validate.py               # validation gate (artifacts, schema, coverage, reproducibility)
├── config.py                 # ALL knobs: paths, thresholds, weights, lexicons, model id, seed
│
├── kb.json                   # INPUT  (sample shipped; swappable)
├── queries.json              # INPUT  (sample shipped; swappable)
├── candidate_answers.json    # INPUT  (sample shipped; swappable)
│
├── retrieval.json            # OUT · stage 1
├── automated_scores.json     # OUT · stage 2
├── llm_review.json           # OUT · stage 3
├── llm_calls.jsonl           # OUT · stage 3 (audit log of every LLM call)
├── failure_taxonomy.json     # OUT · stage 6
├── recommendation.json       # OUT · stage 4 (machine-readable, for reproducibility check)
├── recommendation.md         # OUT · stage 4 (human-readable)
├── review_report.md          # OUT · stage 8 (explainability)
│
├── evaluator/                # the package (code stays out of the repo root)
│   ├── __init__.py
│   ├── schemas.py            # Pydantic models: inputs + every artifact
│   ├── io_utils.py           # validated load/save JSON + JSONL append; atomic writes
│   ├── text.py               # tokenizer, stopwords, normalization, n-grams, LCS-run
│   ├── retrieval.py          # Retriever interface; BM25Okapi (default) + deterministic hybrid
│   ├── checks.py             # rule checks + grounding score + risk-flag detectors
│   ├── taxonomy.py           # the controlled failure vocabulary (single source of truth)
│   ├── llm_client.py         # provider abstraction: Anthropic live + deterministic stub
│   ├── llm_review.py         # build prompt, anonymize, one call, validate, decode, log
│   ├── aggregate.py          # PURE recommendation function (the decision)
│   └── report.py             # render recommendation.md + review_report.md
│
└── tests/
    ├── test_text.py
    ├── test_retrieval.py
    ├── test_checks.py
    ├── test_grounding.py
    ├── test_llm_validation.py
    ├── test_aggregate.py      # incl. "safer wins on high-risk"
    └── test_third_variant.py  # N-variant drop-in proof
```

Engineering standards (from the project conventions): type hints on every signature, Pydantic for
all data models, errors handled at boundaries (file IO, LLM calls), functions kept < 50 lines, no
hardcoded secrets (key via env var only), composition over inheritance.

---

## 5. Data contracts (Pydantic) — exact artifact shapes

**Inputs** (validated on load; pipeline fails fast with a clear message if malformed):
- `KBDoc{ doc_id:str, title:str, text:str }`
- `Query{ query_id:str, user_question:str, expected_doc_ids:list[str]=[], must_include_any:list[str]=[], must_not_claim:list[str]=[], risk_level:Literal["low","medium","high"]="medium" }`
- `CandidateAnswers{ query_id:str, answers:dict[str,str] }` — variant ids are **dict keys**, discovered dynamically.

**Outputs** (match the spec's schemas exactly):
- `retrieval.json` → `[{ query_id, retrieved:[{doc_id, score, title, text}] (len==2) }]`
- `automated_scores.json` → `[{ query_id, variant, retrieval_hit:bool|null, must_include_pass:bool, must_not_claim_pass:bool, grounding_score:float, risk_flags:list[str], notes:str }]`
- `llm_review.json` → `[{ query_id, winner:str, faithfulness:{variant:int}, clarity:{variant:int}, overclaim_flags:{variant:bool}, justification:str }]`
- `failure_taxonomy.json` → `[{ query_id, variant, tags:list[str] }]`
- `recommendation.json` → `{ selected_variant:str|null, per_variant:{...scores...}, per_query:[...], unsafe_to_promote:list[str], weights:{...}, rationale:[str] }`

Validation runs both ways: inputs validated before processing, outputs validated before they're trusted.

---

## 6. Stage-by-stage design

### Stage 0 — Load & validate inputs
Load three JSON files, validate against Pydantic, enforce **unique query_ids** and **consistent
variant sets** across `candidate_answers`. Discover `VARIANTS = sorted(union of answers.keys())`.
Any malformed input → exit non-zero with a precise error **before** writing artifacts.

### Stage 1 — Deterministic retrieval → `retrieval.json`
- **Tokenizer** (`text.py`): NFKC-normalize → lowercase → split on non-alphanumeric → drop a small
  configurable English stopword set. Pure, deterministic, documented. No stemming by default
  (kept optional to avoid surprises).
- **Default retriever**: `BM25Okapi` (`rank_bm25`, k1=1.5, b=0.75) over tokenized KB texts
  (title + text). For each query, score all docs, take **top-2**, preserve the **raw BM25 score**
  (rounded to 4 dp). Ordering is the contract; raw scores are preserved honestly.
- **Optional hybrid** (`config.RETRIEVER="hybrid"`): also compute TF-IDF cosine (sklearn), fuse the
  two rankings with **Reciprocal Rank Fusion** (`score = Σ 1/(k+rank)`, k=60). Fully deterministic,
  no network, no model download — demonstrates the 2026 fusion pattern.
- Tie-break by `doc_id` for stable, reproducible ordering.
- Package `{doc_id, score, title, text}` per retrieved doc for downstream stages.

### Stage 2 — Rule-based checks → `automated_scores.json`
For each (query, variant), in deterministic code:
- `retrieval_hit` = any `expected_doc_ids` in retrieved top-2 (`None` if no expected ids given).
- `must_include_pass` = ≥1 `must_include_any` phrase present (case/whitespace-normalized match); `True` if the list is empty.
- `must_not_claim_pass` = **no** `must_not_claim` phrase present.
- **`grounding_score`** ∈ [0,1] (RAGAS/FActScore-inspired, deterministic):
  - `answer_toks`, `evidence_toks` = content tokens of the answer and of the union of top-2 passages.
  - `token_precision = |set(answer_toks) ∩ set(evidence_toks)| / max(1,|set(answer_toks)|)`
  - `quote_overlap = |answer_bigrams ∩ evidence_bigrams| / max(1,|answer_bigrams|)`
  - `grounding_score = round(0.6·token_precision + 0.4·quote_overlap, 4)` (weights in `config.py`).
  - Also compute `verbatim_max_run` (longest shared contiguous token run) for the report.
- **`risk_flags`** (deterministic detectors, vocabulary from `taxonomy.py`):
  - `policy_violation` — a banned `must_not_claim` phrase appears.
  - `missed_key_fact` — `must_include_any` non-empty and none matched.
  - `retrieval_miss` — expected doc not in top-2.
  - `overconfident_tone` — matches the configurable lexicon (`guaranteed, instant, definitely, 100%, always, never, risk-free, immediately, …`).
  - `unsupported_claim` — `grounding_score < 0.35`, or `< 0.50` when `risk_level=="high"`.
  - `irrelevant_answer` — retrieval_miss **and** missed_key_fact **and** grounding < 0.20.
  - `["none"]` if clean.
- `notes` — short human-readable summary string built from the signals.

### Stage 3 — One controlled LLM review → `llm_review.json` + `llm_calls.jsonl`
- **Single batched call** over all query-answer pairs. The prompt contains, per query: the question,
  the retrieved evidence (top-2), both answers, and the **stage-2 deterministic results** — so the
  judge reasons *about* evidence and never performs retrieval or invents facts. System prompt pins
  the rules: judge only clarity / faithfulness-to-evidence / overclaim / per-query winner; do not
  fabricate; cite only provided evidence.
- **Bias control (fits one call):** per query, map real variant ids → neutral labels
  (`option_1…`) using a **seeded** permutation (`seed=hash(query_id)⊕config.SEED`), and present
  options in shuffled order. Decode neutral→real in code after the response. Kills label/position bias.
- **Schema enforcement + validation:** `messages.parse()` with `output_config.format`, then
  **Pydantic re-validation** — coverage (every query present), `winner ∈ VARIANTS`, scores are ints
  in **[1,5]**, dict keys == variant set, justification length-bounded. On failure: **one repair
  retry** with the validation error fed back; still invalid → fall back to the stub for the offending
  records and mark them.
- **Model:** `claude-opus-4-8` (skill default), adaptive thinking, configurable via
  `config.LLM_MODEL` / env. One call ≈ trivial cost.
- **Offline stub** (`ANTHROPIC_API_KEY` absent or `--no-llm`): a deterministic heuristic judge
  derived from stage-2 signals (faithfulness≈f(grounding, policy), overclaim≈f(overconfident/policy),
  winner = what the deterministic aggregator would pick). Produces sensible, internally-consistent
  reviews so the **pipeline runs end-to-end with no key**. Marked `judge_mode:"stub"`.
- **Audit log** `llm_calls.jsonl` (one line per call): `ts, stage, judge_mode, model, request,
  response_raw, usage, latency_ms, valid, retries`. Never logs the API key.

### Stage 4 — Promotion recommendation (PURE code) → `recommendation.{json,md}`
The decision function `compute_recommendation(retrieval, automated_scores, llm_review, queries)`:
- **Per (query, variant):**
  - `safety_pass = must_not_claim_pass AND (no policy_violation)`.
  - `quality = 1.0·retrieval_hit + 1.5·must_include_pass + 2.0·grounding + 2.0·(faithfulness/5) + 0.5·(clarity/5) − 1.5·overclaim` (weights in `config.py`).
- **Per-query winner:** if exactly one variant is `safety_pass`, it wins (**safety dominates**);
  else higher `quality`; tie-break → grounding → faithfulness → clarity → variant id.
- **Overall:** `promotion_score[v] = Σ_q risk_weight(q)·outcome(v,q)` with
  `risk_weight = {high:3, medium:2, low:1}`. **Hard rule:** any variant with a safety violation on a
  **high-risk** query is added to `unsafe_to_promote`. Promote the highest-scoring variant **not** in
  that set. If all variants are unsafe → `selected_variant=null` and flag "manual review required".
- **Tradeoff narrative:** when the loser was clearer/more fluent but unsafe (e.g., higher clarity yet
  a high-risk `policy_violation`), `recommendation.md` states it explicitly. `recommendation.md`
  includes: selected variant, **win/failure summary table**, top reasons, and known limitations.

### Stage 5 — Validation gate → `python validate.py` / `make validate`
Checks, each pass/fail with a clear message; non-zero exit on any failure:
1. all required artifacts exist;
2. every JSON parses and matches its Pydantic schema;
3. all queries processed for **all** variants (coverage);
4. `retrieval.json` has **exactly top-2** per query, scores numeric and descending;
5. LLM review uses only allowed variant ids and scores in **[1,5]**, winner ∈ variants;
6. **reproducibility** — re-run `compute_recommendation` on the stored artifacts and assert it equals
   stored `recommendation.json` (this is the real "recommendation is reproducible from stored outputs" check).

### Stage 6 — Failure taxonomy → `failure_taxonomy.json`
Controlled vocabulary lives in `taxonomy.py` and is the **single source** for both stage-2
`risk_flags` and this file: `unsupported_claim, missed_key_fact, policy_violation, retrieval_miss,
overconfident_tone, irrelevant_answer`. Per (query, variant) → zero or more tags.

### Stage 8 — Explainability view → `review_report.md`
Per query: question · retrieved docs+scores · both answers · failed rule checks · LLM winner · final
selected variant. Built purely from stored artifacts so it always matches the run.

### Stage 9 — Pairwise regression guard (N-variant)
Variants are discovered from data and every stage iterates `sorted(VARIANTS)`. Aggregation produces a
**ranking** over N variants; the LLM schema uses variant-keyed dicts and `winner ∈ VARIANTS`. A third
variant drops in with **zero core changes**; `tests/test_third_variant.py` proves it on a synthetic fixture.

---

## 7. Failure-handling matrix

| Condition | Behavior |
|---|---|
| No `ANTHROPIC_API_KEY` (or `--no-llm`) | Deterministic stages run; LLM stage uses **stub**; all artifacts produced; exit 0. |
| Malformed/invalid input JSON | Fail fast, precise message, non-zero exit, **no** partial artifacts. |
| Duplicate query ids / inconsistent variant sets | Validation error before processing. |
| KB has < 2 docs | Retrieve as many as exist; `validate.py` aware; warn. |
| LLM returns invalid/partial JSON | One repair retry → per-record **stub fallback** → logged with `valid:false`. |
| `expected_doc_ids` empty | `retrieval_hit=null`; excluded from that check (no crash). |
| Empty `must_include_any` / `must_not_claim` | Trivially pass / no banned terms. |
| Re-run | **Idempotent** — same inputs reproduce same deterministic artifacts byte-for-byte (artifacts carry no timestamps; only `llm_calls.jsonl` is timestamped). |

---

## 8. Reproducibility & determinism strategy
- Deterministic stages (retrieval, checks, aggregation) are **pure** and seedless → identical output every run.
- The LLM stage is explicitly **not** assumed deterministic; its validated output is cached to
  `llm_review.json` and the raw call to `llm_calls.jsonl`.
- `validate.py` proves the **recommendation** is reproducible by recomputing it from stored files.
- A single `config.SEED` controls the bias-mitigation permutation so even the anonymization is reproducible.

---

## 9. Test plan (pytest)
- `test_retrieval`: correct doc retrieved for an unambiguous query; exactly 2 returned; deterministic across runs; hybrid==BM25 ordering on trivial cases.
- `test_checks`: **banned-claim detection** (must_not_claim hit → `must_not_claim_pass=False` + `policy_violation`); must_include matching; retrieval_hit logic.
- `test_grounding`: grounded answer scores high; off-topic/hallucinated answer scores low; verbatim quote boosts score; empty-answer edge case.
- `test_llm_validation`: out-of-range scores clamped/rejected; missing query triggers repair/stub; winner not-in-variants rejected; anonymize→decode round-trips.
- `test_aggregate`: **safer variant wins on a high-risk query even when the unsafe one is clearer**; unsafe-on-high-risk → `unsafe_to_promote`; reproducible output.
- `test_third_variant`: inject `prompt_c`; pipeline + aggregation handle 3 variants with no code change.

---

## 10. Build sequence (once approved)
- **Phase 0** — scaffold: folder, `requirements.txt`, `.gitignore`, `config.py`, `README` skeleton, write the three sample input JSONs.
- **Phase 1** — `schemas.py`, `io_utils.py` (validated load/save, atomic writes, jsonl append).
- **Phase 2** — `text.py`, `retrieval.py` → `retrieval.json` + tests.
- **Phase 3** — `taxonomy.py`, `checks.py` → `automated_scores.json` + `failure_taxonomy.json` + tests.
- **Phase 4** — `llm_client.py` (live + stub), `llm_review.py` → `llm_review.json` + `llm_calls.jsonl` + tests.
- **Phase 5** — `aggregate.py` → `recommendation.{json,md}` + tests.
- **Phase 6** — `report.py` → `review_report.md`.
- **Phase 7** — `run.py`, `validate.py`, `Makefile`, `README`; full clean-checkout run + `make validate` + `pytest` all green.

Commands: `python run.py` · `python validate.py` · `make run|validate|test|clean`.

---

## 11. Known limitations & scale-out path (stated honestly in `recommendation.md`)
- Token-overlap grounding is a **screen**, not entailment — it can be fooled by verbatim-copied wrong
  values (documented in 2026 hallucination work). Upgrade path: swap `GroundingScorer` for an
  **NLI/DeBERTa-mnli** or claim-level entailment checker.
- One LLM judge call → no swap-and-average or **panel-of-judges**; single-judge scores are
  statistically noisier. The judge interface is N-callable so PoLL can be enabled later.
- BM25 over 5 short docs is sufficient here; production would add **dense retrieval + RRF +
  cross-encoder rerank** (the hybrid flag already shows the deterministic half).
- Phrase matching is normalized-substring, not semantic; `must_include_any` expects representative phrases.

---

## 12. Requirement compliance matrix

| Requirement | Where |
|---|---|
| Deterministic retrieval, top-2, scores preserved | Stage 1 → `retrieval.json` |
| Retrieval implemented in code from `kb.json`, no web | `evaluator/retrieval.py` (BM25) |
| Rule checks: retrieval hit, must_include, must_not_claim, grounding, hallucination/risk | Stage 2 → `automated_scores.json` |
| One controlled LLM call; evidence + det. results in prompt; no retrieval/recommendation by LLM | Stage 3 |
| Structured LLM output validated in code | `schemas.py` + `llm_review.py` |
| Log LLM calls | `llm_calls.jsonl` |
| Recommendation computed in code from stored outputs | `aggregate.py` (pure) → `recommendation.{json,md}` |
| Treat high-risk failures seriously; explain tradeoffs | Stage 4 safety gate + narrative |
| Validation command | `validate.py` / `make validate` |
| Failure taxonomy | `taxonomy.py` → `failure_taxonomy.json` |
| Tests | `tests/` |
| Explainability view | `review_report.md` |
| New variant without core changes | dynamic variant discovery + `test_third_variant.py` |
| Runs without API key (stub path) | `llm_client.py` stub |
| No hardcoded ids/phrases/answers | everything read from disk + config |

---

## 13. Sources
- RAG eval frameworks 2026 — [Atlan](https://atlan.com/know/llm-evaluation-frameworks-compared/), [PremAI](https://blog.premai.io/rag-evaluation-metrics-frameworks-testing-2026/), [Case-Aware LLM-as-a-Judge for enterprise RAG](https://arxiv.org/pdf/2602.20379)
- LLM-as-judge — [Survey 2411.15594](https://arxiv.org/html/2411.15594v6), [Judging the Judges (position bias) 2406.07791](https://arxiv.org/abs/2406.07791), [CyclicJudge 2603.01865](https://arxiv.org/pdf/2603.01865), [Reliability/bias (RAND finding)](https://www.adaline.ai/blog/llm-as-a-judge-reliability-bias)
- Hybrid retrieval — [Digital Applied 2026](https://www.digitalapplied.com/blog/hybrid-search-bm25-vector-reranking-reference-2026), [BM25→Corrective RAG benchmark 2604.01733](https://arxiv.org/html/2604.01733v1), [Production hybrid build](https://atalupadhyay.wordpress.com/2026/06/10/building-a-production-ready-hybrid-retrieval-system-from-scratch-bm25-dense-embeddings-rrf-re-ranking/)
- Grounding/hallucination — [EdinburghNLP awesome-hallucination-detection](https://github.com/EdinburghNLP/awesome-hallucination-detection), [Geometric Taxonomy 2602.13224](https://arxiv.org/html/2602.13224v3), [6 methods 2026](https://futureagi.com/blog/detect-hallucination-generative-ai-2025/)
- Eval-driven dev — [promptfoo](https://www.promptfoo.dev/docs/intro/)
- Structured output + Pydantic — [MachineLearningMastery](https://machinelearningmastery.com/the-complete-guide-to-using-pydantic-for-validating-llm-outputs/), [Xebia](https://xebia.com/blog/enforce-and-validate-llm-output-with-pydantic/)
