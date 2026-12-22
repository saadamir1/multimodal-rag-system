from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    index_dir: Path = ROOT / "data" / "index"
    public_dir: Path = ROOT / "data" / "public"
    sample_dir: Path = ROOT / "data" / "public"
    gold_path: Path = ROOT / "eval" / "gold.jsonl"
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    clip_model: str = "openai/clip-vit-base-patch32"
    chunk_size: int = 800
    chunk_overlap: int = 120
    bm25_k: int = 40
    dense_k: int = 40
    fuse_k: int = 30
    rerank_k: int = 6
    rrf_k: int = 60
    mmr_lambda: float = 0.72
    min_retrieve_score: float = 0.012
    use_dense: bool = True
    use_rerank: bool = True
    use_clip: bool = True
    use_mmr: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        index = Path(os.getenv("MMRAG_INDEX_DIR", str(ROOT / "data" / "index")))
        return cls(
            index_dir=index,
            use_dense=os.getenv("MMRAG_USE_DENSE", "1") != "0",
            use_rerank=os.getenv("MMRAG_USE_RERANK", "1") != "0",
            use_clip=os.getenv("MMRAG_USE_CLIP", "1") != "0",
            use_mmr=os.getenv("MMRAG_USE_MMR", "1") != "0",
        )
