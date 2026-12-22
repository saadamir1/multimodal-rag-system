from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ChunkKind = Literal["text", "table", "image", "caption"]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    page: int
    kind: ChunkKind
    text: str
    section: str = ""
    image_path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Chunk":
        payload = dict(raw)
        payload.setdefault("section", "")
        payload.setdefault("image_path", "")
        payload.setdefault("extra", {})
        return cls(**payload)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int
    routes: list[str] = field(default_factory=list)

    def citation(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "source": self.chunk.source_path,
            "page": self.chunk.page,
            "kind": self.chunk.kind,
            "section": self.chunk.section,
            "score": round(self.score, 4),
        }


@dataclass
class Answer:
    query: str
    text: str
    refused: bool
    citations: list[dict[str, Any]]
    hits: list[Hit]
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.text,
            "refused": self.refused,
            "citations": self.citations,
            "mode": self.mode,
            "hits": [
                {
                    "chunk_id": hit.chunk.chunk_id,
                    "score": hit.score,
                    "routes": hit.routes,
                    "kind": hit.chunk.kind,
                    "page": hit.chunk.page,
                    "preview": hit.chunk.text[:240],
                }
                for hit in self.hits
            ],
        }
