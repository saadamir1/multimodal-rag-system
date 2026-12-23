from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from mmrag.retrieve.local_model import resolve_model
from mmrag.types import Chunk


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class MiniLMEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(resolve_model(model_name))

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class HashEmbedder:
    """Deterministic fallback so the index can still be saved without MiniLM."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.md5(token.encode("utf-8")).hexdigest()
                out[row, int(digest, 16) % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class DenseIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.encode([chunk.text for chunk in chunks]) if chunks else np.zeros((0, 1), dtype=np.float32)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.matrix.size == 0:
            return []
        query_vec = self.embedder.encode([query])[0]
        scores = self.matrix @ query_vec
        ranked = np.argsort(-scores)[:k]
        return [(int(idx), float(scores[idx])) for idx in ranked if scores[idx] > 0]
