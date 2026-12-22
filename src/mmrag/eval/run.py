from __future__ import annotations

import json
from collections import defaultdict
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
    slice_hits: dict[str, list[float]] = defaultdict(list)
    for item in gold:
        hits = pipeline.retrieve(item["query"])
        retrieved_docs = []
        retrieved_kinds = []
        retrieved_text = " ".join(hit.chunk.text.lower() for hit in hits[:k])
        for hit in hits:
            if hit.chunk.doc_id not in retrieved_docs:
                retrieved_docs.append(hit.chunk.doc_id)
            retrieved_kinds.append(hit.chunk.kind)
        relevant = set(item.get("relevant_docs") or [])
        answer = pipeline.ask(item["query"])
        slice_name = item.get("slice") or "text"
        if item.get("should_refuse"):
            refuse_total += 1
            refuse_ok += int(answer.refused)
            answer_rows.append({"id": item["id"], "refused": answer.refused, "ok": answer.refused, "slice": slice_name})
            continue
        recall = recall_at_k(retrieved_docs, relevant, k)
        gold_bits = [token.lower() for token in item.get("answer_contains") or []]
        span_hit = all(bit in retrieved_text for bit in gold_bits) if gold_bits else False
        retrieval_rows.append(
            {
                "id": item["id"],
                "recall@k": recall,
                "mrr": mrr(retrieved_docs, relevant),
                "ndcg@k": ndcg_at_k(retrieved_docs, relevant, k),
                "span_hit": span_hit,
                "slice": slice_name,
            }
        )
        slice_hits[slice_name].append(recall)
        text = answer.text.lower()
        contains_ok = all(bit in text for bit in gold_bits)
        cited_docs = {cite["doc_id"] for cite in answer.citations}
        expected_kind = item.get("kind")
        kind_hit = (expected_kind in retrieved_kinds[:k]) if expected_kind else None
        answer_rows.append(
            {
                "id": item["id"],
                "contains_ok": contains_ok,
                "refused": answer.refused,
                "citation_precision": citation_precision(list(cited_docs), relevant),
                "mode": answer.mode,
                "slice": slice_name,
                "kind_hit": kind_hit,
            }
        )

    def avg(rows: list[dict], key: str) -> float:
        return round(sum(row[key] for row in rows) / len(rows), 3) if rows else 0.0

    answered = [row for row in answer_rows if "contains_ok" in row]
    kind_rows = [row for row in answered if row.get("kind_hit") is not None]
    slices = {
        name: {"n": len(values), "recall@k": round(sum(values) / len(values), 3)}
        for name, values in slice_hits.items()
        if values
    }
    return {
        "n": len(gold),
        "retrieval": {
            "recall@k": avg(retrieval_rows, "recall@k"),
            "mrr": avg(retrieval_rows, "mrr"),
            "ndcg@k": avg(retrieval_rows, "ndcg@k"),
            "span_hit@k": avg(retrieval_rows, "span_hit"),
            "k": k,
        },
        "answers": {
            "contains_acc": round(sum(row["contains_ok"] for row in answered) / len(answered), 3) if answered else 0.0,
            "citation_precision": avg(answered, "citation_precision"),
            "kind_hit": round(sum(1 for row in kind_rows if row["kind_hit"]) / len(kind_rows), 3) if kind_rows else 0.0,
        },
        "refusal": {
            "n": refuse_total,
            "accuracy": round(refuse_ok / refuse_total, 3) if refuse_total else 0.0,
        },
        "slices": slices,
        "rows": {"retrieval": retrieval_rows, "answers": answer_rows},
    }
