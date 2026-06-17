import pytest

from evaluator.retrieval import build_retriever, run_retrieval
from evaluator.schemas import KBDoc, Query
import config

KB = [
    KBDoc(doc_id="A", title="Cats", text="cats purr and meow softly"),
    KBDoc(doc_id="B", title="Cars", text="cars drive fast on highways"),
    KBDoc(doc_id="C", title="Boats", text="boats float on water"),
]


def _q(text):
    return [Query(query_id="Q1", user_question=text)]


def test_retrieves_expected_doc_on_top():
    rec = run_retrieval(KB, _q("how do cats meow"))[0]
    assert rec.retrieved[0].doc_id == "A"


def test_returns_exactly_top_n():
    rec = run_retrieval(KB, _q("anything about water boats"))[0]
    assert len(rec.retrieved) == config.TOP_N


def test_deterministic_across_runs():
    a = run_retrieval(KB, _q("cars on highways"))[0]
    b = run_retrieval(KB, _q("cars on highways"))[0]
    assert [(d.doc_id, d.score) for d in a.retrieved] == [(d.doc_id, d.score) for d in b.retrieved]


def test_scores_descending():
    rec = run_retrieval(KB, _q("cats meow"))[0]
    scores = [d.score for d in rec.retrieved]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_retriever_also_works():
    # Hybrid is an optional path that depends on scikit-learn/scipy. Skip cleanly
    # if that stack is unavailable/broken in the environment (the default BM25
    # path has no such dependency).
    try:
        retriever = build_retriever(KB, "hybrid")
        rec = run_retrieval(KB, _q("how do cats meow"), retriever)[0]
    except ImportError as exc:
        pytest.skip(f"hybrid retriever needs a working scikit-learn/scipy: {exc}")
    assert rec.retrieved[0].doc_id == "A"
    assert len(rec.retrieved) == config.TOP_N
