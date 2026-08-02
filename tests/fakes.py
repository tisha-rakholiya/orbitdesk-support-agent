"""Test-only fakes. Never used by the real CLI or the recorded demo."""
from src.generation import GenerationBackend


class AlwaysUngroundedBackend(GenerationBackend):
    """Always returns an answer with zero overlap with the retrieved context,
    so verification always fails. Used to prove the retry -> safe_failure
    path terminates instead of looping forever."""

    name = "always-ungrounded-test-fake"

    def generate(self, question, context_docs):
        return "Purple elephants juggle spreadsheets while whistling opera tunes."
