from __future__ import annotations

import re
from pathlib import Path

from mmrag.config import Settings
from mmrag.generate.answer import build_answer
from mmrag.ingest.pdf import ingest_pdf
from mmrag.public_corpus import ensure_public_corpus
from mmrag.retrieve.bm25 import BM25Index, tokenize
from mmrag.retrieve.clip_index import ClipIndex
from mmrag.retrieve.dense import DenseIndex, HashEmbedder, MiniLMEmbedder
from mmrag.retrieve.hybrid import mmr_select, reciprocal_rank_fusion
from mmrag.retrieve.rerank import CrossEncoderReranker, identity_rerank
from mmrag.retrieve.rewrite import hinted_doc, rewrite_query
from mmrag.store import IndexStore
from mmrag.types import Answer, Chunk, Hit

STOP = {
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "was", "were",
    "what", "which", "who", "when", "how", "did", "does", "do",
}

# Paraphrase words that may be absent from NIST PDFs. Missing these is not OOV.
QUESTION_WORDS = STOP | {
    "about", "according", "achieve", "call", "called", "company", "define", "depict",
    "every", "exactly", "listed", "mandatory", "mean", "means", "number", "organize",
    "publication", "should", "shown", "stand", "tell", "this", "that",
    "every", "each", "about",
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
        self.clip_error: str | None = None
        self.rerank_error: str | None = None

    def seed_sample(self) -> list[Path]:
        return ensure_public_corpus(self.settings.public_dir)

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
        kinds: dict[str, int] = {}
        for chunk in chunks:
            kinds[chunk.kind] = kinds.get(chunk.kind, 0) + 1
        self.store.save(
            chunks,
            dense.matrix,
            {
                "docs": [pdf.name for pdf in pdfs],
                "chunks": len(chunks),
                "kinds": kinds,
                "embedder": self.embedder_name,
            },
        )
        self.load()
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
        self.clip_error = None
        if self.settings.use_clip:
            try:
                self.clip = ClipIndex(self.chunks, self.settings.clip_model)
            except Exception as exc:
                self.clip = None
                self.clip_error = str(exc)
        self.reranker = None
        self.rerank_error = None
        if self.settings.use_rerank:
            try:
                self.reranker = CrossEncoderReranker(self.settings.rerank_model)
            except Exception as exc:
                self.reranker = None
                self.rerank_error = str(exc)

    def retrieve(self, query: str) -> list[Hit]:
        if not self.chunks:
            self.load()
        if not self.chunks or self.bm25 is None:
            return []
        search_query = rewrite_query(query)
        rare = set(self.bm25.rare_tokens(query))
        doc_hint = hinted_doc(query)
        phrases = _query_phrases(query)
        prefer_kind = _prefer_kind(query)
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        bm25_hits = self.bm25.search(query, self.settings.bm25_k)
        bm25_ids = [self.chunks[idx].chunk_id for idx, _ in bm25_hits]
        rank_lists = [bm25_ids]
        routes: dict[str, list[str]] = {chunk_id: ["bm25"] for chunk_id in bm25_ids}
        if search_query != query:
            rewrite_hits = self.bm25.search(search_query, self.settings.bm25_k)
            rewrite_ids = [self.chunks[idx].chunk_id for idx, _ in rewrite_hits]
            rank_lists.append(rewrite_ids)
            for chunk_id in rewrite_ids:
                routes.setdefault(chunk_id, []).append("rewrite")

        if self.settings.use_dense and self.dense_ready and self.dense is not None:
            dense_hits = self.dense.search(search_query, self.settings.dense_k)
            dense_ids = [self.chunks[idx].chunk_id for idx, _ in dense_hits]
            rank_lists.append(dense_ids)
            for chunk_id in dense_ids:
                routes.setdefault(chunk_id, []).append("dense")

        if self.clip is not None:
            clip_hits = self.clip.search(search_query, 10)
            clip_ids = [chunk_id for chunk_id, _ in clip_hits]
            if clip_ids:
                rank_lists.append(clip_ids)
                for chunk_id in clip_ids:
                    routes.setdefault(chunk_id, []).append("clip")

        fused = reciprocal_rank_fusion(rank_lists, k=self.settings.rrf_k)[: self.settings.fuse_k]
        seen_ids = {chunk_id for chunk_id, _ in fused}
        for token in rare:
            for idx, _score in self.bm25.search(token, 8):
                chunk_id = self.chunks[idx].chunk_id
                if chunk_id not in seen_ids:
                    fused.append((chunk_id, 0.01))
                    seen_ids.add(chunk_id)
                    routes.setdefault(chunk_id, []).append("rare")
        hits = []
        wants_pub = _wants_publication(query)
        for rank, (chunk_id, score) in enumerate(fused, start=1):
            if chunk_id not in by_id:
                continue
            if chunk_id.endswith("-meta") and not wants_pub:
                continue
            chunk = by_id[chunk_id]
            text_l = chunk.text.lower()
            boost = 0.10 * len(rare & set(tokenize(chunk.text)))
            boost += 0.04 * sum(1 for phrase in phrases if phrase in text_l)
            if doc_hint and chunk.doc_id == doc_hint:
                boost += 0.008
            if prefer_kind and chunk.kind == prefer_kind:
                boost += 0.015
            figure_no = _figure_number(query)
            if figure_no and (f"fig. {figure_no}" in text_l or f"figure {figure_no}" in text_l):
                boost += 0.06
            table_no = _table_number(query)
            if table_no and f"table {table_no}" in text_l:
                boost += 0.05
            hits.append(Hit(chunk=chunk, score=score + boost, rank=rank, routes=routes.get(chunk_id, [])))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        hits = [Hit(chunk=hit.chunk, score=hit.score, rank=rank, routes=hit.routes) for rank, hit in enumerate(hits, start=1)]
        if self.settings.use_mmr:
            hits = mmr_select(hits, self.settings.fuse_k, self.settings.mmr_lambda)
        if self.reranker is not None:
            return self.reranker.rerank(query, hits, self.settings.rerank_k)
        return identity_rerank(hits, self.settings.rerank_k)

    def ask(self, query: str) -> Answer:
        hits = self.retrieve(query)
        if not hits or not self._enough_evidence(query, hits):
            return Answer(
                query=query,
                text="I do not have that information in the indexed documents.",
                refused=True,
                citations=[],
                hits=hits,
                mode="refuse",
            )
        return build_answer(query, hits, min_score=0.0)

    def _enough_evidence(self, query: str, hits: list[Hit]) -> bool:
        query_tokens = _content_tokens(query)
        if not query_tokens or self.bm25 is None:
            return False
        missing = [
            token
            for token in self.bm25.missing_tokens(query)
            if token in query_tokens and token not in QUESTION_WORDS
        ]
        if missing:
            return False
        rare = [
            token
            for token in self.bm25.rare_tokens(query)
            if token in query_tokens and token not in QUESTION_WORDS
        ]
        if rare:
            matched: set[str] = set()
            for hit in hits[:5]:
                matched |= set(rare) & set(tokenize(hit.chunk.text))
            return (len(matched) / len(rare)) >= 0.5
        best = 0.0
        for hit in hits[:5]:
            overlap = query_tokens & _content_tokens(hit.chunk.text)
            best = max(best, len(overlap) / len(query_tokens))
        return best >= 0.34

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


def _query_phrases(query: str) -> list[str]:
    tokens = [token for token in tokenize(query) if token not in STOP and (len(token) > 1 or token.isdigit())]
    phrases = []
    for size in (3, 2):
        for idx in range(0, max(len(tokens) - size + 1, 0)):
            phrases.append(" ".join(tokens[idx : idx + size]))
    return phrases


def _prefer_kind(query: str) -> str | None:
    lowered = query.lower()
    if "table" in lowered:
        return "table"
    if "figure" in lowered or "fig." in lowered:
        return "caption"
    return None


def _figure_number(query: str) -> str | None:
    match = re.search(r"\b(?:figure|fig\.?)\s*(\d+)\b", query, re.I)
    return match.group(1) if match else None


def _table_number(query: str) -> str | None:
    match = re.search(r"\btable\s*(\d+)\b", query, re.I)
    return match.group(1) if match else None


def _wants_publication(query: str) -> bool:
    lowered = query.lower()
    return any(token in lowered for token in ("publication", "published", "publication number"))
