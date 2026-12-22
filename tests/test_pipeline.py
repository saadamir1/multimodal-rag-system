from pathlib import Path

from mmrag.config import Settings
from mmrag.eval.run import evaluate
from mmrag.pipeline import RAGPipeline
from mmrag.public_corpus import PUBLIC_DIR


def test_public_corpus_retrieve_and_refuse(tmp_path: Path):
    settings = Settings(
        index_dir=tmp_path / "index",
        public_dir=PUBLIC_DIR,
        sample_dir=PUBLIC_DIR,
        gold_path=Path(__file__).resolve().parents[1] / "eval" / "gold.jsonl",
        use_dense=False,
        use_rerank=False,
        use_clip=False,
        use_mmr=True,
    )
    pipeline = RAGPipeline(settings)
    pipeline.seed_sample()
    stats = pipeline.ingest_dir(settings.public_dir)
    assert stats["docs"] == 3
    assert stats["chunks"] > 80
    assert stats["kinds"].get("table", 0) >= 1
    assert stats["kinds"].get("image", 0) >= 1
    assert stats["kinds"].get("caption", 0) >= 1

    answer = pipeline.ask("Which Functions organize the CSF Core?")
    assert answer.refused is False
    assert "GOVERN" in answer.text
    assert answer.citations

    refused = pipeline.ask("Who won the 1998 world cup?")
    assert refused.refused is True

    report = evaluate(pipeline, settings.gold_path)
    assert report["retrieval"]["recall@k"] >= 0.6
    assert report["refusal"]["accuracy"] >= 0.66
