from mmrag.eval.metrics import mrr, ndcg_at_k, recall_at_k
from mmrag.generate.cite import validate_citations
from mmrag.types import Chunk, Hit


def test_validate_citations_rejects_unknown_ids():
    chunk = Chunk("abc123", "doc", "doc.pdf", 1, "text", "Revenue was 48.6 million.")
    hits = [Hit(chunk=chunk, score=0.2, rank=1, routes=["bm25"])]
    bad = validate_citations("Revenue was 48.6 [source:nope]", hits)
    good = validate_citations("Revenue was 48.6 [source:abc123]", hits)
    assert bad["ok"] is False
    assert good["ok"] is True


def test_retrieval_metrics():
    retrieved = ["d2", "d1", "d3"]
    relevant = {"d1"}
    assert recall_at_k(retrieved, relevant, 2) == 1.0
    assert mrr(retrieved, relevant) == 0.5
    assert ndcg_at_k(retrieved, relevant, 2) > 0
