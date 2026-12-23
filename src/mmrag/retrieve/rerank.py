from __future__ import annotations

from mmrag.retrieve.local_model import resolve_model
from mmrag.types import Chunk, Hit


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(resolve_model(model_name))

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, hit.chunk.text) for hit in hits]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(hits, scores), key=lambda item: float(item[1]), reverse=True)
        out: list[Hit] = []
        for rank, (hit, score) in enumerate(ranked[:k], start=1):
            out.append(Hit(chunk=hit.chunk, score=float(score), rank=rank, routes=hit.routes + ["rerank"]))
        return out


def identity_rerank(hits: list[Hit], k: int) -> list[Hit]:
    trimmed = hits[:k]
    return [Hit(chunk=hit.chunk, score=hit.score, rank=rank, routes=hit.routes) for rank, hit in enumerate(trimmed, start=1)]


def chunk_map(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {chunk.chunk_id: chunk for chunk in chunks}
