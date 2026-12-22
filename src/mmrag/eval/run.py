from __future__ import annotations

import json
from pathlib import Path

from mmrag.eval.metrics import citation_precision, mrr, ndcg_at_k, recall_at_k
from mmrag.pipeline import RAGPipeline


def load_gold(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evaluate(pipeline: RAGPipeline, gold_path: Path, k: int = 5) -> dict:
    gold = load_gold(gold_path)
    retrieval_rows = []
    answer_rows = []
    refuse_ok = 0
    refuse_total = 0
    for item in gold:
        hits = pipeline.retrieve(item["query"])
        retrieved_docs = []
        for hit in hits:
            if hit.chunk.doc_id not in retrieved_docs:
                retrieved_docs.append(hit.chunk.doc_id)
        relevant = set(item.get("relevant_docs") or [])
        answer = pipeline.ask(item["query"])
        if item.get("should_refuse"):
            refuse_total += 1
            refuse_ok += int(answer.refused)
            answer_rows.append({"id": item["id"], "refused": answer.refused, "ok": answer.refused})
            continue
        retrieval_rows.append(
            {
                "id": item["id"],
                "recall@k": recall_at_k(retrieved_docs, relevant, k),
                "mrr": mrr(retrieved_docs, relevant),
                "ndcg@k": ndcg_at_k(retrieved_docs, relevant, k),
            }
        )
        text = answer.text.lower()
        contains_ok = all(token.lower() in text for token in item.get("answer_contains") or [])
        cited_docs = {cite["doc_id"] for cite in answer.citations}
        answer_rows.append(
            {
                "id": item["id"],
                "contains_ok": contains_ok,
                "refused": answer.refused,
                "citation_precision": citation_precision(list(cited_docs), relevant),
                "mode": answer.mode,
            }
        )
    def avg(rows: list[dict], key: str) -> float:
        return round(sum(row[key] for row in rows) / len(rows), 3) if rows else 0.0

    answered = [row for row in answer_rows if "contains_ok" in row]
    return {
        "n": len(gold),
        "retrieval": {
            "recall@k": avg(retrieval_rows, "recall@k"),
            "mrr": avg(retrieval_rows, "mrr"),
            "ndcg@k": avg(retrieval_rows, "ndcg@k"),
            "k": k,
        },
        "answers": {
            "contains_acc": round(sum(row["contains_ok"] for row in answered) / len(answered), 3) if answered else 0.0,
            "citation_precision": avg(answered, "citation_precision"),
        },
        "refusal": {
            "n": refuse_total,
            "accuracy": round(refuse_ok / refuse_total, 3) if refuse_total else 0.0,
        },
        "rows": {"retrieval": retrieval_rows, "answers": answer_rows},
    }
