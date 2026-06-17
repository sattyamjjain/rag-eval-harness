"""Stage 1: deterministic retrieval and evidence packaging.

Default retriever is BM25 (Okapi). A fully-deterministic hybrid (BM25 + TF-IDF
fused with Reciprocal Rank Fusion) is available behind ``config.RETRIEVER`` for
parity with the 2026 production retrieval pattern -- no neural model and no
network call, so it stays reproducible. A cross-encoder reranker would slot in
behind the same ``Retriever`` interface without touching the rest of the pipeline.
"""
from __future__ import annotations

from typing import Optional, Protocol

import config
from evaluator.schemas import KBDoc, Query, RetrievalRecord, RetrievedDoc
from evaluator.text import tokenize


class Retriever(Protocol):
    """A retriever scores every KB doc for a query (higher = more relevant)."""

    def scores(self, query_text: str) -> list[float]: ...


class BM25Retriever:
    def __init__(self, docs: list[KBDoc]) -> None:
        from rank_bm25 import BM25Okapi

        self.docs = docs
        corpus = [tokenize(f"{d.title} {d.text}") for d in docs]
        self.bm25 = BM25Okapi(corpus, k1=config.BM25_K1, b=config.BM25_B)

    def scores(self, query_text: str) -> list[float]:
        return list(self.bm25.get_scores(tokenize(query_text)))


class HybridRetriever:
    """BM25 + TF-IDF cosine, fused with Reciprocal Rank Fusion. Deterministic."""

    def __init__(self, docs: list[KBDoc]) -> None:
        try:
            from rank_bm25 import BM25Okapi
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.docs = docs
            corpus = [tokenize(f"{d.title} {d.text}") for d in docs]
            self.bm25 = BM25Okapi(corpus, k1=config.BM25_K1, b=config.BM25_B)
            self.vectorizer = TfidfVectorizer()
            self.tfidf = self.vectorizer.fit_transform([" ".join(t) for t in corpus])
        except ImportError as exc:
            raise ImportError(
                "hybrid retriever requires a working scikit-learn/scipy install; "
                "use the default 'bm25' retriever instead"
            ) from exc

    def scores(self, query_text: str) -> list[float]:
        from sklearn.metrics.pairwise import cosine_similarity

        toks = tokenize(query_text)
        bm = [float(x) for x in self.bm25.get_scores(toks)]
        qv = self.vectorizer.transform([" ".join(toks)])
        cos = [float(x) for x in cosine_similarity(qv, self.tfidf)[0]]
        return _rrf_fuse([bm, cos])


def _rrf_fuse(score_lists: list[list[float]], k: Optional[int] = None) -> list[float]:
    k = k or config.RRF_K
    n = len(score_lists[0])
    fused = [0.0] * n
    for scores in score_lists:
        order = sorted(range(n), key=lambda i: (-scores[i], i))
        for rank, idx in enumerate(order):
            fused[idx] += 1.0 / (k + rank + 1)
    return fused


def build_retriever(docs: list[KBDoc], kind: Optional[str] = None) -> Retriever:
    kind = kind or config.RETRIEVER
    if kind == "hybrid":
        return HybridRetriever(docs)
    if kind == "bm25":
        return BM25Retriever(docs)
    raise ValueError(f"unknown retriever {kind!r} (expected 'bm25' or 'hybrid')")


def run_retrieval(
    kb: list[KBDoc], queries: list[Query], retriever: Optional[Retriever] = None
) -> list[RetrievalRecord]:
    """Return the top-N evidence docs per query with preserved scores."""
    retriever = retriever or build_retriever(kb)
    records: list[RetrievalRecord] = []
    for query in queries:
        scores = retriever.scores(query.user_question)
        # Rank by score desc, tie-break by doc_id for stable, reproducible output.
        ranked = sorted(range(len(kb)), key=lambda i: (-scores[i], kb[i].doc_id))
        top = ranked[: config.TOP_N]
        retrieved = [
            RetrievedDoc(
                doc_id=kb[i].doc_id,
                score=round(float(scores[i]), 4),
                title=kb[i].title,
                text=kb[i].text,
            )
            for i in top
        ]
        records.append(RetrievalRecord(query_id=query.query_id, retrieved=retrieved))
    return records
