from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mmrag.types import Chunk


class IndexStore:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        self.chunks_path = index_dir / "chunks.jsonl"
        self.meta_path = index_dir / "meta.json"
        self.dense_path = index_dir / "dense.npy"

    def save(self, chunks: list[Chunk], dense: np.ndarray | None, meta: dict) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self.chunks_path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if dense is not None:
            np.save(self.dense_path, dense)

    def load_chunks(self) -> list[Chunk]:
        if not self.chunks_path.exists():
            return []
        chunks = []
        with self.chunks_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    chunks.append(Chunk.from_dict(json.loads(line)))
        return chunks

    def load_dense(self) -> np.ndarray | None:
        if not self.dense_path.exists():
            return None
        return np.load(self.dense_path)

    def load_meta(self) -> dict:
        if not self.meta_path.exists():
            return {}
        return json.loads(self.meta_path.read_text(encoding="utf-8"))
