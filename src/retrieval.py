"""
retrieval.py
------------
Retrieval backend used by the Triage and Retrieval nodes.

Design decision (documented for the README / interview):
We define an EmbeddingBackend interface with two implementations:

1. HFEmbeddingBackend — the REAL backend. Loads a local Hugging Face
   sentence-transformers model (default: "sentence-transformers/all-MiniLM-L6-v2",
   ~80MB, CPU-friendly, well suited to an 8GB-RAM laptop with no GPU).
   This is what the recorded demo and the actual graph runs must use, per the
   assignment's "local Hugging Face embedding model" requirement.

2. TfidfEmbeddingBackend — an OFFLINE TEST DOUBLE using scikit-learn's
   TfidfVectorizer + cosine similarity. It needs no model download and no
   internet access. It exists ONLY so that:
     (a) the graph's control flow (routing, retries, loop protection) can be
         unit-tested quickly and deterministically, and
     (b) `python -m src.graph` has a fast smoke-test mode.
   It is never used for the actual recorded run — that always uses
   HFEmbeddingBackend. This satisfies the assignment's own requirement for
   "at least one automated test that verifies graph routing without depending
   on the exact wording produced by the model."

Both backends implement the same `embed(texts) -> np.ndarray` and
`most_similar(query, docs, k) -> List[(Doc, score)]` interface so the rest of
the graph does not care which one is active.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .loader import Doc


class EmbeddingBackend:
    name = "base"

    def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def most_similar(self, query: str, docs: List[Doc], k: int = 4) -> List[Tuple[Doc, float]]:
        doc_vecs = self.embed([d.text for d in docs])
        query_vec = self.embed([query])[0]
        scores = _cosine_sim(query_vec, doc_vecs)
        order = np.argsort(-scores)[:k]
        return [(docs[i], float(scores[i])) for i in order]


def _cosine_sim(vec, matrix):
    vec_norm = vec / (np.linalg.norm(vec) + 1e-8)
    mat_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return mat_norm @ vec_norm


class TfidfEmbeddingBackend(EmbeddingBackend):
    """Offline, dependency-light test double. Not used for the real demo."""

    name = "tfidf-test-double"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._TfidfVectorizer = TfidfVectorizer
        self._vectorizer = None
        self._corpus_cache = None

    def embed(self, texts: List[str]) -> np.ndarray:
        # Fit-on-the-fly per call so this stays a pure function of `texts`.
        # Fine for a 53-chunk corpus; not meant to scale.
        vec = self._TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(texts)
        return matrix.toarray()

    def most_similar(self, query: str, docs: List[Doc], k: int = 4) -> List[Tuple[Doc, float]]:
        # TF-IDF needs query and corpus embedded in the SAME vector space,
        # so fit once on corpus+query together.
        from sklearn.feature_extraction.text import TfidfVectorizer
        texts = [d.text for d in docs] + [query]
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(texts).toarray()
        doc_vecs, query_vec = matrix[:-1], matrix[-1]
        scores = _cosine_sim(query_vec, doc_vecs)
        order = np.argsort(-scores)[:k]
        return [(docs[i], float(scores[i])) for i in order]


class HFEmbeddingBackend(EmbeddingBackend):
    """
    REAL backend. Requires: pip install sentence-transformers torch
    First run downloads the model from Hugging Face (needs internet once);
    later runs are fully local/offline.
    """

    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(self._model.encode(texts, convert_to_numpy=True))


def get_backend(kind: str = "hf") -> EmbeddingBackend:
    """Factory. kind='hf' for the real run, kind='tfidf' for fast offline tests."""
    if kind == "tfidf":
        return TfidfEmbeddingBackend()
    if kind == "hf":
        return HFEmbeddingBackend()
    raise ValueError(f"Unknown backend kind: {kind}")
