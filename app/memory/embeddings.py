"""Local embedding providers.

SentenceTransformerEmbedder is the real model (loaded once per process).
HashingEmbedder is a deterministic bag-of-words stand-in for fast unit tests;
it must be selected explicitly and is never used as a silent fallback.
"""

from __future__ import annotations

import hashlib
import re
import threading
from typing import Any, Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


_MODEL_CACHE: dict[str, object] = {}
_MODEL_INFER_LOCKS: dict[str, threading.Lock] = {}
_MODEL_LOCK = threading.Lock()


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.name = model_name
        with _MODEL_LOCK:
            if model_name not in _MODEL_CACHE:
                from sentence_transformers import SentenceTransformer

                _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
                _MODEL_INFER_LOCKS[model_name] = threading.Lock()
            self._model = _MODEL_CACHE[model_name]
            self._lock = _MODEL_INFER_LOCKS[model_name]
        self.dim = int(self._model.get_sentence_embedding_dimension())  # type: ignore[attr-defined]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            vecs = self._model.encode(  # type: ignore[attr-defined]
                texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32
            )
        return np.asarray(vecs, dtype=np.float32)


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Deterministic lexical embedder for tests (no semantics beyond shared tokens)."""

    def __init__(self, dim: int = 256) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in _TOKEN.findall(t.lower()):
                h = int(hashlib.md5(tok[:6].encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


def valid_content_vectors(embedder: Embedder, records: list[Any]) -> dict[str, np.ndarray]:
    """Return vectors matching embedder.name/dim, re-embedding missing or stale rows in one batch."""
    out: dict[str, np.ndarray] = {}
    stale: list[Any] = []
    for r in records:
        model_tag = r.metadata.get("embedding_model") if isinstance(r.metadata, dict) else None
        if r.embedding and len(r.embedding) == embedder.dim and (not model_tag or model_tag == embedder.name):
            out[r.memory_id] = np.asarray(r.embedding, dtype=np.float32)
        else:
            stale.append(r)
    if stale:
        vecs = embedder.embed([r.value for r in stale])
        for r, v in zip(stale, vecs):
            out[r.memory_id] = np.asarray(v, dtype=np.float32)
    return out


def build_embedder(model_name: str) -> Embedder:
    if model_name.startswith("hashing"):
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
