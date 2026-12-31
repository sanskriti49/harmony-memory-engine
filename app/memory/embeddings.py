"""Local sentence embedders (PyTorch or ONNX) and a deterministic one for tests."""

from __future__ import annotations

import hashlib
import importlib.util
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


class OnnxEmbedder:
    """The same model and vectors as SentenceTransformerEmbedder without PyTorch, for small servers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.name = model_name
        repo = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        self._tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=256)
        self._tokenizer.enable_padding()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self._session = onnxruntime.InferenceSession(hf_hub_download(repo, "onnx/model.onnx"), options,
                                                     providers=["CPUExecutionProvider"])
        self.dim = int(self._session.get_outputs()[0].shape[-1])

    def embed(self, texts: list[str]) -> np.ndarray:
        parts = [self._batch(texts[i:i + 32]) for i in range(0, len(texts), 32)]
        return np.concatenate(parts) if parts else np.zeros((0, self.dim), dtype=np.float32)

    def _batch(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch([text.strip() for text in texts])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        tokens = self._session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        weights = mask[..., None].astype(np.float32)
        mean = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
        return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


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
    if importlib.util.find_spec("sentence_transformers") is None:
        return OnnxEmbedder(model_name)
    return SentenceTransformerEmbedder(model_name)
