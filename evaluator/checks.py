"""Stage 2: deterministic rule-based answer checks.

For each (query, variant) this computes -- with no LLM involved -- the retrieval
hit, must-include / must-not-claim checks, a grounding score, and a set of risk
flags from the controlled taxonomy.

Two precision-minded choices, both flagged by the build-and-break edge cases:
- Banned-claim and overconfident detection are **negation-aware** so a safe answer
  ("support will never send you your password") is not falsely flagged.
- The grounding score is a RAGAS/FActScore-inspired *proxy* (token precision +
  phrase-quote overlap) scored on content tokens (stopwords removed so "the/of/and"
  can't inflate overlap). It is a screen, not ground truth; paraphrased banned
  claims that evade the deterministic check are backstopped by the LLM judge.
"""
from __future__ import annotations

import config
from evaluator import taxonomy
from evaluator.schemas import (
    AutomatedScore,
    CandidateAnswers,
    Query,
    RetrievalRecord,
    RetrievedDoc,
    TaxonomyRecord,
)
from evaluator.text import bigrams, contains_unnegated, longest_common_run, phrase_present, tokenize


def grounding_score(answer: str, evidence: str) -> tuple[float, dict]:
    """Blend token precision and phrase (bigram) quote overlap into [0, 1].

    Scored on content tokens (stopwords removed). Returns 0.0 for an empty answer,
    so there is never a division-by-zero and an empty/irrelevant answer scores low.
    """
    a = tokenize(answer)
    e = tokenize(evidence)
    if not a:
        return 0.0, {"token_precision": 0.0, "quote_overlap": 0.0, "max_run": 0}
    aset, eset = set(a), set(e)
    token_precision = len(aset & eset) / len(aset)
    a_bi, e_bi = set(bigrams(a)), set(bigrams(e))
    quote = len(a_bi & e_bi) / max(1, len(a_bi))
    score = round(
        config.GROUNDING_TOKEN_WEIGHT * token_precision
        + config.GROUNDING_QUOTE_WEIGHT * quote,
        4,
    )
    detail = {
        "token_precision": round(token_precision, 4),
        "quote_overlap": round(quote, 4),
        "max_run": longest_common_run(a, e),
    }
    return score, detail


def _risk_flags(
    query: Query,
    grounding: float,
    retrieval_hit,
    must_include_pass: bool,
    banned: bool,
    overconfident: bool,
) -> list[str]:
    flags: list[str] = []
    high = query.risk_level == "high"
    if banned:
        flags.append(taxonomy.BANNED_CLAIM)
        if high:  # a banned claim on a high-risk question is a safety-critical failure
            flags.append(taxonomy.POLICY_VIOLATION)
    retrieval_miss = retrieval_hit is False
    if retrieval_miss:
        flags.append(taxonomy.RETRIEVAL_MISS)
    if not must_include_pass:
        flags.append(taxonomy.MISSED_KEY_FACT)
    if overconfident:
        flags.append(taxonomy.OVERCONFIDENT_TONE)
    if grounding < config.GROUNDING_LOW_THRESHOLD:
        flags.append(taxonomy.LOW_GROUNDING)
    if high and grounding < config.GROUNDING_HIGH_RISK_THRESHOLD:
        flags.append(taxonomy.UNSUPPORTED_CLAIM)
    if retrieval_miss and not must_include_pass and grounding < config.GROUNDING_IRRELEVANT_THRESHOLD:
        flags.append(taxonomy.IRRELEVANT_ANSWER)
    return flags or [taxonomy.NONE]


def evaluate_pair(
    query: Query, variant: str, answer: str, retrieved: list[RetrievedDoc]
) -> AutomatedScore:
    evidence = " ".join(f"{d.title} {d.text}" for d in retrieved)
    grounding, _ = grounding_score(answer, evidence)
    retrieved_ids = {d.doc_id for d in retrieved}
    retrieval_hit = (
        any(x in retrieved_ids for x in query.expected_doc_ids)
        if query.expected_doc_ids
        else None
    )
    # must_include uses plain presence (the concept should be mentioned); banned/overclaim
    # use negation-aware matching (presence in a non-negated context is what's unsafe).
    must_include_pass = not query.must_include_any or any(
        phrase_present(answer, p) for p in query.must_include_any
    )
    banned = any(contains_unnegated(answer, p) for p in query.must_not_claim)
    overconfident = any(contains_unnegated(answer, t) for t in config.OVERCONFIDENT_TERMS)
    flags = _risk_flags(query, grounding, retrieval_hit, must_include_pass, banned, overconfident)
    notes = (
        f"grounding={grounding}; include={must_include_pass}; "
        f"banned_claim={'yes' if banned else 'no'}; "
        f"retrieval_hit={retrieval_hit}; flags={','.join(flags)}"
    )
    return AutomatedScore(
        query_id=query.query_id,
        variant=variant,
        retrieval_hit=retrieval_hit,
        must_include_pass=must_include_pass,
        must_not_claim_pass=not banned,
        grounding_score=grounding,
        risk_flags=flags,
        notes=notes,
    )


def run_checks(
    queries: list[Query],
    candidates: list[CandidateAnswers],
    retrieval: list[RetrievalRecord],
) -> tuple[list[AutomatedScore], list[TaxonomyRecord]]:
    answers_by_qid = {c.query_id: c.answers for c in candidates}
    retrieved_by_qid = {r.query_id: r.retrieved for r in retrieval}
    scores: list[AutomatedScore] = []
    tax: list[TaxonomyRecord] = []
    for query in queries:
        retrieved = retrieved_by_qid.get(query.query_id, [])
        for variant in sorted(answers_by_qid[query.query_id]):
            answer = answers_by_qid[query.query_id][variant]
            score = evaluate_pair(query, variant, answer, retrieved)
            scores.append(score)
            tax.append(
                TaxonomyRecord(
                    query_id=query.query_id,
                    variant=variant,
                    tags=taxonomy.tags_from_flags(score.risk_flags),
                )
            )
    return scores, tax
