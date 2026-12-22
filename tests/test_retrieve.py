from mmrag.retrieve.bm25 import BM25Index
from mmrag.retrieve.hybrid import mmr_select, reciprocal_rank_fusion
from mmrag.retrieve.rewrite import hinted_doc, rewrite_query
from mmrag.types import Chunk, Hit


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc",
        source_path="doc.pdf",
        page=1,
        kind="text",
        text=text,
    )


def test_bm25_boosts_rare_query_token():
    chunks = [
        _chunk("a", "Organizational Profile defines the current cybersecurity outcomes."),
        _chunk("b", "Confabulation is confidently stated but erroneous or false content."),
        _chunk("c", "A Community Profile is developed for a particular sector."),
    ]
    hits = BM25Index(chunks).search("How does the Generative AI Profile define Confabulation?", k=2)
    assert hits
    assert hits[0][0] == 1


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


def test_mmr_prefers_a_second_topic():
    hits = [
        Hit(chunk=_chunk("a", "GOVERN IDENTIFY PROTECT DETECT RESPOND RECOVER"), score=0.9, rank=1),
        Hit(chunk=_chunk("b", "GOVERN IDENTIFY PROTECT DETECT RESPOND RECOVER extra"), score=0.8, rank=2),
        Hit(chunk=_chunk("c", "Confabulation is erroneous or false content"), score=0.7, rank=3),
    ]
    picked = mmr_select(hits, k=2, lambda_mult=0.5)
    ids = [hit.chunk.chunk_id for hit in picked]
    assert ids[0] == "a"
    assert "c" in ids


def test_rewrite_keeps_original_and_adds_alias():
    rewritten = rewrite_query("What is the AI RMF publication number?")
    assert "AI RMF" in rewritten
    assert "nist ai 100-1" in rewritten.lower()
    assert hinted_doc("Which Functions organize the CSF Core?") == "nist-csf-2.0"
    assert hinted_doc("How does the Generative AI Profile define Confabulation?") == "nist-ai-600-1"
