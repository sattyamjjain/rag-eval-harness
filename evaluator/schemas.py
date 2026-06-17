"""Pydantic models for every input and every derived artifact.

These models are the data contracts of the harness. Inputs are validated on
load (fail fast); LLM output is validated before it is trusted (defense in
depth). Variant ids are never hardcoded -- they are dict keys discovered from
candidate_answers.json.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator

# --- Inputs ---------------------------------------------------------------

VALID_RISK = {"low", "medium", "high"}


class KBDoc(BaseModel):
    doc_id: str
    title: str
    text: str


class Query(BaseModel):
    query_id: str
    user_question: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    must_include_any: list[str] = Field(default_factory=list)
    must_not_claim: list[str] = Field(default_factory=list)
    risk_level: str = "medium"

    @field_validator("risk_level")
    @classmethod
    def _known_risk(cls, v: str) -> str:
        if v not in VALID_RISK:
            raise ValueError(f"risk_level {v!r} must be one of {sorted(VALID_RISK)}")
        return v


class CandidateAnswers(BaseModel):
    query_id: str
    answers: dict[str, str]

    @field_validator("answers")
    @classmethod
    def _non_empty(cls, v: dict[str, str]) -> dict[str, str]:
        if not v:
            raise ValueError("answers must contain at least one variant")
        return v


# --- Artifacts ------------------------------------------------------------


class RetrievedDoc(BaseModel):
    doc_id: str
    score: float
    title: str
    text: str


class RetrievalRecord(BaseModel):
    query_id: str
    retrieved: list[RetrievedDoc]


class AutomatedScore(BaseModel):
    query_id: str
    variant: str
    retrieval_hit: Optional[bool]
    must_include_pass: bool
    must_not_claim_pass: bool
    grounding_score: float
    risk_flags: list[str]
    notes: str


class LLMQueryReview(BaseModel):
    query_id: str
    winner: str
    faithfulness: dict[str, int]
    clarity: dict[str, int]
    overclaim_flags: dict[str, bool]
    justification: str

    @field_validator("faithfulness", "clarity")
    @classmethod
    def _scores_in_range(cls, v: dict[str, int]) -> dict[str, int]:
        for key, score in v.items():
            if not (1 <= int(score) <= 5):
                raise ValueError(f"score {score} for {key!r} out of range 1..5")
        return v


class TaxonomyRecord(BaseModel):
    query_id: str
    variant: str
    tags: list[str]


class JudgeDiagnosticRecord(BaseModel):
    query_id: str
    variant: str
    deterministic: dict
    llm: dict
    judge_conflict: bool
    note: str
