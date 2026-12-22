from __future__ import annotations

from collections import defaultdict

from mmrag.retrieve.bm25 import tokenize
from mmrag.types import Hit


def reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranks in rank_lists:
        for rank, chunk_id in enumerate(ranks, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def _jaccard(left: str, right: str) -> float:
    a = set(tokenize(left))
    b = set(tokenize(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def mmr_select(hits: list[Hit], k: int, lambda_mult: float = 0.72) -> list[Hit]:
    if not hits:
        return []
    peak = max(hit.score for hit in hits) or 1.0
    selected: list[Hit] = []
    rest = list(hits)
    while rest and len(selected) < k:
        best_idx = 0
        best_score = float("-inf")
        for idx, hit in enumerate(rest):
            relevance = hit.score / peak
            diversity = 0.0
            if selected:
                diversity = max(_jaccard(hit.chunk.text, chosen.chunk.text) for chosen in selected)
            score = (lambda_mult * relevance) - ((1.0 - lambda_mult) * diversity)
            if score > best_score:
                best_score = score
                best_idx = idx
        chosen = rest.pop(best_idx)
        selected.append(
            Hit(
                chunk=chosen.chunk,
                score=chosen.score,
                rank=len(selected) + 1,
                routes=chosen.routes + (["mmr"] if "mmr" not in chosen.routes else []),
            )
        )
    return selected
