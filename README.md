# OrbitDesk Support Agent Network

An AI agent network, built with LangGraph and local Hugging Face models, that
answers support questions about the fictional "OrbitDesk" product using only
the supplied knowledge base and resolved-case history.

Built for the Tantrabodh AI (OPC) Private Limited AI Engineer Internship
assignment.

---

## AI Tool Disclosure (required by the assignment)

Claude (Anthropic) was used as a coding assistant throughout this project —
for architecture design, writing the Python source, drafting this README,
and debugging. Specifically:

- The overall node/graph design (triage heuristics, the retrieval/generation
  backend interfaces, the verification/retry logic) was designed and
  reasoned through together with Claude.
- All code was run and its output inspected before being kept (see "What was
  actually verified in this repo" below) — nothing here is unverified
  AI output.
- The candidate (me) is responsible for, and can explain and modify, every
  part of this implementation, including the parts Claude helped write.
- One thing I overrode: an earlier version of the triage node only used a
  single embedding-score threshold to decide `requires_clarification`. I
  asked for the added `VAGUE_PHRASES` / short-question heuristic after
  noticing the score-only version misclassified Q-003 ("Our data sync is not
  working...") as `answerable` — the score alone wasn't a reliable enough
  signal for genuinely vague questions.

---

## What was actually verified in this repo (vs. what still needs a real run)

This was built and tested using two **offline test-double backends** (see
`src/retrieval.py` and `src/generation.py`):
- `TfidfEmbeddingBackend` (scikit-learn TF-IDF + cosine similarity) instead
  of the real Hugging Face embedding model
- `TemplateGenerationBackend` (deterministic string template) instead of the
  real local Hugging Face LLM

This was a deliberate choice, not a shortcut: it let the **graph
orchestration itself** — conditional routing, the retry loop, loop
protection, node logging — be fully built and tested quickly and
deterministically, and it directly produces the automated test the
assignment asks for ("verify graph routing without depending on the exact
wording produced by the model" — see `tests/test_graph_routing.py`).

**Verified with the test doubles (7/7 automated tests passing):**
- All 5 required sample questions route to the correct classification
- The verification-failure path retries exactly once, then safely fails,
  and does not loop
- `node_log` correctly shows every node that ran

**Still to do on your machine (needs internet once, for model download):**
1. `pip install -r requirements.txt`
2. `python run_cli.py demo` (no `--fast` flag) — this uses the real
   `sentence-transformers/all-MiniLM-L6-v2` embedding model and the real
   `Qwen/Qwen2.5-0.5B-Instruct` generation model, regenerates
   `sample_outputs/*.json` with real model answers, and prints load-time /
   latency numbers to fill into the table below.
3. Re-run `pytest tests/ -v` if you want (it still uses the fast backends by
   design — that's intentional, see above).
4. Record the demo video per the assignment's video requirements, using the
   real (non-`--fast`) CLI output.

---

## Architecture

![Graph architecture](graph_diagram.png)

Four responsibilities, each a LangGraph node, sharing one typed state
(`src/state.py: GraphState`):

1. **Triage** (`src/nodes.py: make_triage_node`) — a deterministic regex
   safety net for out-of-scope/prompt-injection requests, then a
   confidence-scored classification (`answerable` /
   `requires_clarification` / `requires_escalation` / `out_of_scope`) using
   an early retrieval pass.
2. **Retrieval** (`make_retrieval_node`) — reuses triage's search or runs a
   fresh one, returns the top-k passages (knowledge base + resolved cases).
3. **Generation** (`make_generation_node`) — branches by classification:
   fixed policy response for `out_of_scope` (no model call), a templated
   clarifying question for `requires_clarification`, or a real local-LLM
   call constrained to the retrieved context for `answerable` /
   `requires_escalation`.
4. **Verification** (`make_verification_node`) — checks the answer is
   non-empty, has sources, and has enough lexical overlap with the retrieved
   context to be considered "grounded." On failure, requests **one** retry
   (with narrowed context); if that also fails, returns a `safe_failure`
   response instead of looping.

**Orchestration requirements met:**
- Shared typed state: `GraphState` (TypedDict), one object threaded through
  every node.
- Conditional routing: `route_after_triage` (skip retrieval for
  out-of-scope), `route_after_verification` (retry vs. end).
- Retry / fallback path: verification → generation retry → safe_failure.
- Deterministic/model separation: triage's regex safety net and
  verification's grounding check are plain Python; only the Generation node
  calls a model.
- Node execution logs: every node appends to `state["node_log"]`
  (see example traces above and in `sample_outputs/*.json` once regenerated).
- Loop protection: `revision_count` is capped at 1 inside
  `verification_node` itself, so the maximum possible node calls for one
  question is bounded (triage → retrieval → generation → verification →
  generation → verification = 6), never unbounded.

---

## Local Models

| Role | Model | Notes |
|---|---|---|
| Embedding / retrieval | `sentence-transformers/all-MiniLM-L6-v2` | ~80MB, CPU-only, chosen for low RAM footprint |
| Generation | `Qwen/Qwen2.5-0.5B-Instruct` | ~1GB as float32 weights, instruction-tuned, CPU-only |

**Exact revisions used:** Qwen/Qwen2.5-0.5B-Instruct @ commit `7ae557604adf67be50417f59c2c2f167def9a775`
`python -c "from transformers import AutoModelForCausalLM; m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); print(m.config._commit_hash)"`

**Model load time / response latency:** printed automatically by
`run_cli.py` under the `[timing]` lines — fill in real numbers here after
your run:

| Metric | Value |
|---|---|
| Embedding model load time | 81.61 s |
| Generation model load time | 177.14 s |
| Average response latency | 14.17 s |

**Offline confirmation:** after the first run (which downloads the models),
you can turn off Wi-Fi and re-run `python run_cli.py ask "..."` (without
`--fast`) to confirm it still works fully offline — mention this explicitly
in the video per the assignment's requirement.

---

## Hardware

Developed and tested on: **8 GB RAM, Intel Core i5-1335U (no dedicated
GPU)**. Both models were chosen specifically to run comfortably CPU-only on
this spec. If your machine has more RAM/a GPU, you can swap in a larger
model (e.g. `Qwen/Qwen2.5-1.5B-Instruct` or `microsoft/Phi-3-mini-4k-instruct`)
by changing `MODEL_NAME` in `src/generation.py`.

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
# Fast offline sanity check (no model download, ~1 second):
python run_cli.py ask "Can a read-only user create API credentials?" --fast

# Real run (downloads ~1.1GB of models on first call):
python run_cli.py ask "Can a read-only user create API credentials?"

# Run all 5 required sample questions and save JSON to sample_outputs/:
python run_cli.py demo
```

## Testing

```bash
pytest tests/ -v
```

Runs 7 tests: the 5 required test cases (routing only, backend-independent)
plus one loop-protection test and one node-log completeness test. All use
the offline test-double backends by design (see disclosure above) so they
run in under 2 seconds with no network access.

---

## Design Trade-offs & Known Limitations (for the video)

1. **Triage is heuristic, not learned.** The classification thresholds
   (`CLARIFY_SCORE_THRESHOLD`, the vague-phrase list, the escalation regex
   patterns) were tuned by hand against this 53-chunk fixture. This was a
   deliberate trade-off for the 3–4 hour time budget — a small trained
   classifier or a model-based triage prompt would generalize better to an
   unseen, larger knowledge base, but wasn't necessary to prove the
   orchestration pattern here. **This is the limitation I'd fix first with
   more time.**
2. **Grounding check is lexical, not semantic.** Verification's "is this
   answer supported by the context" check counts word overlap. It would miss
   a paraphrased-but-correct answer (false failure) and could be fooled by
   an answer that reuses context words in a wrong combination (false pass).
   A small NLI/entailment model would be a more accurate but heavier
   alternative.
3. **Company chunking is heading-based, not fixed-size.** Chosen because the
   knowledge base is small and each `##` section is already a coherent unit;
   would need revisiting for a much larger or less well-structured KB.
4. **No reranking model.** The assignment allows "embedding, reranking, or
   classification" for retrieval; this implementation uses embeddings only.
   A cross-encoder reranker over the top-10 embedding results would likely
   improve precision on ambiguous questions like Q-003.

---

## Repository Structure

```
├── README.md                  (this file)
├── requirements.txt
├── graph_diagram.png
├── make_diagram.py            (regenerates the diagram)
├── run_cli.py                 (CLI entry point)
├── src/
│   ├── state.py                (shared GraphState)
│   ├── loader.py               (knowledge-base + resolved-case loader)
│   ├── retrieval.py            (HF + TF-IDF embedding backends)
│   ├── generation.py           (HF + template generation backends)
│   ├── nodes.py                (triage / retrieval / generation / verification)
│   └── graph.py                (LangGraph wiring)
├── tests/
│   ├── test_graph_routing.py   (required automated test)
│   └── fakes.py                (test-only fake backend for loop-protection test)
├── data/                       (supplied assignment material, unmodified)
└── sample_outputs/             (JSON output per required test case)
```
