from __future__ import annotations

import argparse
import json
from pathlib import Path

from mmrag.config import Settings
from mmrag.eval.run import evaluate
from mmrag.pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mmrag", description="Multimodal PDF RAG")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("seed", help="Ensure the public NIST PDF corpus is present")

    ingest = sub.add_parser("ingest", help="Index a folder of PDFs")
    ingest.add_argument("folder", nargs="?", default=None)

    ask = sub.add_parser("ask", help="Ask a question against the index")
    ask.add_argument("query")

    sub.add_parser("eval", help="Run the gold retrieval and answer checks")
    sub.add_parser("serve", help="Start the HTTP API")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    pipeline = RAGPipeline(settings)

    if args.cmd == "seed":
        paths = pipeline.seed_sample()
        print(json.dumps({"wrote": [str(path) for path in paths]}, indent=2))
        return 0
    if args.cmd == "ingest":
        folder = Path(args.folder) if args.folder else settings.public_dir
        if not folder.exists() or not list(folder.glob("*.pdf")):
            pipeline.seed_sample()
            folder = settings.public_dir
        print(json.dumps(pipeline.ingest_dir(folder), indent=2))
        return 0
    if args.cmd == "ask":
        pipeline.load()
        print(json.dumps(pipeline.ask(args.query).to_dict(), indent=2))
        return 0
    if args.cmd == "eval":
        pipeline.load()
        report = evaluate(pipeline, settings.gold_path)
        report["lanes"] = {
            "dense": pipeline.dense_ready,
            "embedder": pipeline.embedder_name,
            "clip": pipeline.clip is not None,
            "rerank": pipeline.reranker is not None,
            "clip_error": pipeline.clip_error,
            "rerank_error": pipeline.rerank_error,
        }
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        out = settings.index_dir / "eval_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = {k: report[k] for k in ("n", "retrieval", "answers", "refusal", "slices", "lanes")}
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("mmrag.api:app", host="127.0.0.1", port=8088, reload=False)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
