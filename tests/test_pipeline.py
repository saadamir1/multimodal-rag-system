from pathlib import Path

from mmrag.config import Settings
from mmrag.eval.run import evaluate
from mmrag.pipeline import RAGPipeline


def test_sample_corpus_retrieve_and_refuse(tmp_path: Path):
    settings = Settings(
        index_dir=tmp_path / "index",
        sample_dir=tmp_path / "sample",
        gold_path=Path(__file__).resolve().parents[1] / "eval" / "gold.jsonl",
        use_dense=False,
        use_rerank=False,
        use_clip=False,
    )
    pipeline = RAGPipeline(settings)
    pipeline.seed_sample()
    stats = pipeline.ingest_dir(settings.sample_dir)
    assert stats["docs"] == 5
    assert stats["chunks"] > 8
    assert stats["kinds"].get("table", 0) >= 1
    assert stats["kinds"].get("image", 0) >= 1

    answer = pipeline.ask("What was Northline Water revenue in 2024?")
    assert answer.refused is False
    assert "48.6" in answer.text
    assert answer.citations

    refused = pipeline.ask("Who won the 1998 world cup?")
    assert refused.refused is True

    report = evaluate(pipeline, settings.gold_path)
    assert report["retrieval"]["recall@k"] >= 0.7
    assert report["refusal"]["accuracy"] == 1.0
