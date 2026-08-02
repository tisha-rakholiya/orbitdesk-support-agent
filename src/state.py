"""
state.py
--------
Shared typed state passed between every node in the graph. Using a single
TypedDict (rather than each node inventing its own return shape) is what
LangGraph calls "shared typed state" — every node reads/writes a subset of
these same keys.
"""

from __future__ import annotations
from typing import List, Optional, TypedDict


class SourceRef(TypedDict):
    source_id: str
    passage: str


class GraphState(TypedDict, total=False):
    # ---- input ----
    question: str

    # ---- triage output ----
    classification: str          # answerable | requires_clarification | requires_escalation | out_of_scope | safe_failure
    triage_reason: str
    triage_top_score: float

    # ---- retrieval output ----
    retrieved_ids: List[str]     # doc_ids of retrieved passages, in rank order
    retrieved_texts: List[str]   # matching text, same order (kept for verification/logging)

    # ---- generation output ----
    answer: str
    sources: List[SourceRef]
    clarification_question: Optional[str]

    # ---- verification output ----
    confidence: float
    requires_human: bool
    reason: str
    warnings: List[str]
    verification_passed: bool
    revision_count: int          # loop-protection counter

    # ---- tracing (required by assignment: "logs showing which nodes executed") ----
    node_log: List[str]
