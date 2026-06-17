"""Validated, atomic IO for JSON and JSONL artifacts.

All writes go through a temp file + atomic replace so a crashed run never
leaves a half-written artifact. Inputs are loaded through Pydantic and a set of
cross-file integrity checks so the pipeline fails fast on malformed fixtures.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import config
from evaluator.schemas import CandidateAnswers, KBDoc, Query


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def reset_file(path: Path) -> None:
    if path.exists():
        path.unlink()


class InputError(ValueError):
    """Raised when an input fixture is malformed or internally inconsistent."""


def load_inputs() -> tuple[list[KBDoc], list[Query], list[CandidateAnswers], list[str]]:
    """Load and validate the three input fixtures; return them plus the variant set.

    Variants are discovered dynamically (sorted union of answer keys) and must be
    identical across every query, so the harness generalises to N prompt variants.
    """
    try:
        kb = [KBDoc(**d) for d in load_json(config.KB_PATH)]
        queries = [Query(**q) for q in load_json(config.QUERIES_PATH)]
        candidates = [CandidateAnswers(**c) for c in load_json(config.CANDIDATE_ANSWERS_PATH)]
    except FileNotFoundError as exc:
        raise InputError(f"missing input file: {exc.filename}") from exc
    except Exception as exc:  # pydantic / json errors -> single clear boundary error
        raise InputError(f"invalid input fixture: {exc}") from exc

    _check_unique(kb, queries, candidates)
    variants = _check_variants(candidates)
    _check_alignment(queries, candidates)
    return kb, queries, candidates, variants


def _check_unique(kb: list[KBDoc], queries: list[Query], candidates: list[CandidateAnswers]) -> None:
    for label, ids in (
        ("kb doc_id", [d.doc_id for d in kb]),
        ("query_id", [q.query_id for q in queries]),
        ("candidate query_id", [c.query_id for c in candidates]),
    ):
        if len(ids) != len(set(ids)):
            raise InputError(f"duplicate {label} found")


def _check_variants(candidates: list[CandidateAnswers]) -> list[str]:
    variant_sets = {frozenset(c.answers.keys()) for c in candidates}
    if len(variant_sets) != 1:
        raise InputError(f"inconsistent variant sets across queries: {variant_sets}")
    return sorted(next(iter(variant_sets)))


def _check_alignment(queries: list[Query], candidates: list[CandidateAnswers]) -> None:
    q_ids = {q.query_id for q in queries}
    c_ids = {c.query_id for c in candidates}
    if q_ids != c_ids:
        raise InputError(
            f"queries and candidate_answers cover different query_ids "
            f"(only in queries: {sorted(q_ids - c_ids)}; only in answers: {sorted(c_ids - q_ids)})"
        )
