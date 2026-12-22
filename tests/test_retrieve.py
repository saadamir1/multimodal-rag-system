from mmrag.retrieve.bm25 import BM25Index
from mmrag.retrieve.hybrid import reciprocal_rank_fusion
from mmrag.types import Chunk


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc",
        source_path="doc.pdf",
        page=1,
        kind="text",
        text=text,
    )


def test_bm25_prefers_exact_number():
    chunks = [
        _chunk("a", "North region revenue was 21.4 million."),
        _chunk("b", "The handbook covers retry rules and cash close."),
    ]
    hits = BM25Index(chunks).search("North revenue 21.4", k=2)
    assert hits
    assert hits[0][0] == 0


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    ids = [chunk_id for chunk_id, _ in fused]
    assert ids[0] in {"a", "b"}
    assert "b" in ids[:2]
