"""
generation.py
-------------
Response-generation backend used by the Generation node.

Same pattern as retrieval.py: a real local Hugging Face backend for actual
runs, and a deterministic offline test double for fast automated tests.

REAL backend: HFGenerationBackend
  Model: Qwen/Qwen2.5-0.5B-Instruct
  Why this model: it is small enough to load and run on an 8GB-RAM laptop
  with no GPU (roughly 1-2GB of RAM as float32 weights), while still being an
  instruction-tuned chat model that follows a "use only the provided context"
  system prompt reasonably well. Larger local options (Phi-3-mini, Qwen2.5-1.5B)
  will also work and give better answers if the machine can handle them --
  swap MODEL_NAME below and re-run.

TEST backend: TemplateGenerationBackend
  Produces a deterministic, template-based answer directly from the retrieved
  passages, with no model call at all. Used only by the automated routing
  test (tests/test_graph_routing.py) so that test does not depend on model
  output wording, download time, or hardware.
"""

from __future__ import annotations
from typing import List
from .loader import Doc

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "You are the OrbitDesk support assistant. Answer ONLY using the numbered "
    "context passages given to you. If the context does not contain enough "
    "information, say so plainly instead of guessing. Never invent steps, "
    "settings, or policies that are not in the context. Keep the answer "
    "concise and practical."
)


class GenerationBackend:
    name = "base"

    def generate(self, question: str, context_docs: List[Doc]) -> str:
        raise NotImplementedError


def _build_context_block(context_docs: List[Doc]) -> str:
    lines = []
    for i, d in enumerate(context_docs, 1):
        lines.append(f"[{i}] ({d.doc_id}) {d.text}")
    return "\n".join(lines)


class TemplateGenerationBackend(GenerationBackend):
    """Deterministic test double — no model, no download, no randomness."""

    name = "template-test-double"

    def generate(self, question: str, context_docs: List[Doc]) -> str:
        if not context_docs:
            return "I could not find supporting information for this question."
        top = context_docs[0]
        return (
            f"Based on {top.doc_id}: {top.text[:220]}"
        )


class HFGenerationBackend(GenerationBackend):
    """
    REAL backend. Requires: pip install transformers torch accelerate
    First run downloads the model from Hugging Face (needs internet once);
    later runs are fully local/offline (see README for how to verify this
    with network access disabled).
    """

    def __init__(self, model_name: str = MODEL_NAME, max_new_tokens: int = 220):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.max_new_tokens = max_new_tokens
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32
        )
        self._model.eval()

    def generate(self, question: str, context_docs: List[Doc]) -> str:
        import torch

        context_block = _build_context_block(context_docs)
        user_msg = (
            f"Context passages:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above. If it is not enough, say so."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        text = self._tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        return text.strip()


def get_generation_backend(kind: str = "hf") -> GenerationBackend:
    if kind == "template":
        return TemplateGenerationBackend()
    if kind == "hf":
        return HFGenerationBackend()
    raise ValueError(f"Unknown backend kind: {kind}")
