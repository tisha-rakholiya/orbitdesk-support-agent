#!/usr/bin/env python3
"""
run_cli.py
----------
CLI entry point for the OrbitDesk Support Agent Network.

Usage:
    # Ask a single question (uses REAL local Hugging Face models by default):
    python run_cli.py ask "Can a read-only user create API credentials?"

    # Fast offline smoke test (TF-IDF + template backends, no model download):
    python run_cli.py ask "Can a read-only user create API credentials?" --fast

    # Run all 5 sample questions from data/sample_questions.json and save
    # results to sample_outputs/:
    python run_cli.py demo

    # Same, but with the fast offline backends (useful for a quick check
    # before waiting on the real model download):
    python run_cli.py demo --fast

Timing note (fill in after your real run, for the assignment's "load time /
latency" requirement):
    Embedding model load time:  ~___ s
    Generation model load time: ~___ s
    Average response latency:   ~___ s per question
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.graph import build_graph, run_question, to_output_schema
from src.retrieval import get_backend
from src.generation import get_generation_backend

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "sample_outputs"


def _build(fast: bool):
    kind = "tfidf" if fast else "hf"
    gen_kind = "template" if fast else "hf"

    t0 = time.time()
    embedding_backend = get_backend(kind)
    t1 = time.time()
    generation_backend = get_generation_backend(gen_kind)
    t2 = time.time()

    print(f"[timing] embedding backend ({embedding_backend.name}) load: {t1 - t0:.2f}s")
    print(f"[timing] generation backend ({generation_backend.name}) load: {t2 - t1:.2f}s")

    graph, docs_by_id = build_graph(
        DATA_DIR, embedding_backend=embedding_backend, generation_backend=generation_backend
    )
    return graph


def cmd_ask(args):
    graph = _build(args.fast)
    t0 = time.time()
    final = run_question(graph, args.question)
    elapsed = time.time() - t0

    print("\n=== Execution trace (node_log) ===")
    for line in final["node_log"]:
        print(" ", line)

    print(f"\n[timing] response latency: {elapsed:.2f}s")

    out = to_output_schema(final)
    print("\n=== Structured output ===")
    print(json.dumps(out, indent=2))


def cmd_demo(args):
    graph = _build(args.fast)
    questions = json.loads((DATA_DIR / "sample_questions.json").read_text())["questions"]
    OUTPUT_DIR.mkdir(exist_ok=True)

    for q in questions:
        print("\n" + "=" * 80)
        print(q["question_id"], "-", q["question"])
        t0 = time.time()
        final = run_question(graph, q["question"])
        elapsed = time.time() - t0

        for line in final["node_log"]:
            print("  ", line)
        print(f"  [timing] {elapsed:.2f}s")

        out = to_output_schema(final)
        out_path = OUTPUT_DIR / f"{q['question_id']}.json"
        out_path.write_text(json.dumps(out, indent=2))
        print(f"  -> saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="OrbitDesk Support Agent Network CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--fast", action="store_true", help="Use offline TF-IDF + template backends (no model download)")
    p_ask.set_defaults(func=cmd_ask)

    p_demo = sub.add_parser("demo", help="Run all 5 sample questions and save outputs")
    p_demo.add_argument("--fast", action="store_true", help="Use offline TF-IDF + template backends (no model download)")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
