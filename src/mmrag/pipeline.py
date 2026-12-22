from __future__ import annotations

from pathlib import Path

from mmrag.config import Settings
from mmrag.generate.answer import build_answer
from mmrag.ingest.pdf import ingest_pdf
from mmrag.retrieve.bm25 import BM25Index, tokenize
from mmrag.retrieve.clip_index import ClipIndex
from mmrag.retrieve.dense import DenseIndex, HashEmbedder, MiniLMEmbedder
from mmrag.retrieve.hybrid import reciprocal_rank_fusion
from mmrag.retrieve.rerank import CrossEncoderReranker, identity_rerank
from mmrag.sample_corpus import write_sample_corpus
from mmrag.store import IndexStore
from mmrag.types import Answer, Chunk, Hit

STOP = {
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "was", "were",
    "what", "which", "who", "when", "how", "did", "does", "do",
}


def _content_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOP and len(token) > 1}


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.store = IndexStore(self.settings.index_dir)
        self.chunks: list[Chunk] = []
        self.bm25: BM25Index | None = None
        self.dense: DenseIndex | None = None
        self.clip: ClipIndex | None = None
        self.reranker: CrossEncoderReranker | None = None
        self.embedder_name = "none"
        self.dense_ready = False

    def seed_sample(self) -> list[Path]:
        return write_sample_corpus(self.settings.sample_dir)

    def ingest_dir(self, folder: Path) -> dict:
        pdfs = sorted(folder.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"No PDF files in {folder}")
        image_dir = self.settings.index_dir / "images"
        chunks: list[Chunk] = []
        for pdf in pdfs:
            chunks.extend(
                ingest_pdf(
                    pdf,
                    chunk_size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap,
                    image_dir=image_dir,
                )
            )
        embedder = self._make_embedder()
        dense = DenseIndex(chunks, embedder)
        self.store.save(
            chunks,
            dense.matrix,
            {
                "docs": [pdf.name for pdf in pdfs],
                "chunks": len(chunks),
                "embedder": self.embedder_name,
            },
        )
        self.load()
        kinds = {}
        for chunk in chunks:
            kinds[chunk.kind] = kinds.get(chunk.kind, 0) + 1
        return {"docs": len(pdfs), "chunks": len(chunks), "kinds": kinds, "embedder": self.embedder_name}

    def load(self) -> None:
        self.chunks = self.store.load_chunks()
        self.bm25 = BM25Index(self.chunks)
        embedder = self._make_embedder()
        self.dense = DenseIndex(self.chunks, embedder)
        saved = self.store.load_dense()
        if saved is not None and len(saved) == len(self.chunks):
            self.dense.matrix = saved
        self.clip = None
        if self.settings.use_clip:
            try:
                self.clip = ClipIndex(self.chunks, self.settings.clip_model)
            except Exception:
                self.clip = None
        self.reranker = None
        if self.settings.use_rerank:
            try:
                self.reranker = CrossEncoderReranker(self.settings.rerank_model)
            except Exception:
                self.reranker = None

    def retrieve(self, query: str) -> list[Hit]:
        if not self.chunks:
            self.load()
        if not self.chunks or self.bm25 is None:
            return []
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        bm25_hits = self.bm25.search(query, self.settings.bm25_k)
        bm25_ids = [self.chunks[idx].chunk_id for idx, _ in bm25_hits]
        rank_lists = [bm25_ids]
        routes: dict[str, list[str]] = {chunk_id: ["bm25"] for chunk_id in bm25_ids}

        if self.settings.use_dense and self.dense_ready and self.dense is not None:
            dense_hits = self.dense.search(query, self.settings.dense_k)
            dense_ids = [self.chunks[idx].chunk_id for idx, _ in dense_hits]
            rank_lists.append(dense_ids)
            for chunk_id in dense_ids:
                routes.setdefault(chunk_id, []).append("dense")

        if self.clip is not None:
            clip_hits = self.clip.search(query, 10)
            clip_ids = [chunk_id for chunk_id, _ in clip_hits]
            if clip_ids:
                rank_lists.append(clip_ids)
                for chunk_id in clip_ids:
                    routes.setdefault(chunk_id, []).append("clip")

        fused = reciprocal_rank_fusion(rank_lists, k=self.settings.rrf_k)[: self.settings.fuse_k]
        hits = [
            Hit(chunk=by_id[chunk_id], score=score, rank=rank, routes=routes.get(chunk_id, []))
            for rank, (chunk_id, score) in enumerate(fused, start=1)
            if chunk_id in by_id
        ]
        if self.reranker is not None:
            return self.reranker.rerank(query, hits, self.settings.rerank_k)
        return identity_rerank(hits, self.settings.rerank_k)

    def ask(self, query: str) -> Answer:
        hits = self.retrieve(query)
        if hits and not self._enough_evidence(query, hits[0]):
            return Answer(
                query=query,
                text="I do not have that information in the indexed documents.",
                refused=True,
                citations=[],
                hits=hits,
                mode="refuse",
            )
        return build_answer(query, hits, min_score=0.0)

    def _enough_evidence(self, query: str, hit: Hit) -> bool:
        query_tokens = _content_tokens(query)
        if not query_tokens:
            return False
        overlap = query_tokens & _content_tokens(hit.chunk.text)
        return (len(overlap) / len(query_tokens)) >= 0.34

    def _make_embedder(self):
        if self.settings.use_dense:
            try:
                embedder = MiniLMEmbedder(self.settings.text_model)
                self.embedder_name = self.settings.text_model
                self.dense_ready = True
                return embedder
            except Exception:
                pass
        self.dense_ready = False
        self.embedder_name = "hash-fallback"
        return HashEmbedder()
