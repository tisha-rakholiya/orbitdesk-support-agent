"""
graph.py
--------
Wires the four nodes into a LangGraph StateGraph with conditional routing.

Flow:

    START -> triage -- out_of_scope --> generation -> verification -> END
                 -- else --> retrieval -> generation -> verification -- fail, retries left --> generation
                                                                       -- pass / retries exhausted --> END

Loop protection: verification_node itself increments `revision_count` and
caps retries at `max_revisions` (default 1), after which it force-sets
verification_passed=True with classification="safe_failure" so the
conditional edge always terminates. There is no path that can revisit
triage or retrieval after the first pass, so the maximum possible node
executions for a single question is bounded (triage, retrieval, generation,
verification, generation, verification = 6 node calls) even in the worst case.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from langgraph.graph import StateGraph, END

from .state import GraphState
from .loader import load_all, Doc
from .retrieval import EmbeddingBackend, get_backend
from .generation import GenerationBackend, get_generation_backend
from .nodes import make_triage_node, make_retrieval_node, make_generation_node, make_verification_node


def build_graph(
    data_dir: Path,
    embedding_backend: Optional[EmbeddingBackend] = None,
    generation_backend: Optional[GenerationBackend] = None,
    embedding_kind: str = "hf",
    generation_kind: str = "hf",
):
    docs = load_all(data_dir)
    docs_by_id = {d.doc_id: d for d in docs}

    emb_backend = embedding_backend or get_backend(embedding_kind)
    gen_backend = generation_backend or get_generation_backend(generation_kind)

    triage_node = make_triage_node(docs, emb_backend)
    retrieval_node = make_retrieval_node(docs, emb_backend)
    generation_node = make_generation_node(docs_by_id, gen_backend)
    verification_node = make_verification_node(docs_by_id)

    builder = StateGraph(GraphState)
    builder.add_node("triage", triage_node)
    builder.add_node("retrieval", retrieval_node)
    builder.add_node("generation", generation_node)
    builder.add_node("verification", verification_node)

    builder.set_entry_point("triage")

    def route_after_triage(state: GraphState) -> str:
        if state["classification"] == "out_of_scope":
            return "generation"
        return "retrieval"

    builder.add_conditional_edges(
        "triage", route_after_triage, {"generation": "generation", "retrieval": "retrieval"}
    )
    builder.add_edge("retrieval", "generation")
    builder.add_edge("generation", "verification")

    def route_after_verification(state: GraphState) -> str:
        # verification_node only returns verification_passed=False when a
        # retry is being requested AND the cap has not been hit yet.
        if state.get("verification_passed") is False:
            return "generation"
        return END

    builder.add_conditional_edges(
        "verification", route_after_verification, {"generation": "generation", END: END}
    )

    return builder.compile(), docs_by_id


def run_question(compiled_graph, question: str) -> dict:
    initial_state: GraphState = {
        "question": question,
        "revision_count": 0,
        "node_log": [],
    }
    final_state = compiled_graph.invoke(initial_state)
    return final_state


def to_output_schema(final_state: dict) -> dict:
    """Shape final_state into the required output_schema.json structure."""
    return {
        "classification": final_state.get("classification"),
        "answer": final_state.get("answer") or final_state.get("clarification_question") or "",
        "sources": final_state.get("sources", []),
        "confidence": final_state.get("confidence", 0.0),
        "requires_human": final_state.get("requires_human", False),
        "reason": final_state.get("reason", final_state.get("triage_reason", "")),
        "clarification_question": final_state.get("clarification_question"),
        "warnings": final_state.get("warnings", []),
    }
