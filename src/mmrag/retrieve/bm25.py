from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from mmrag.types import Chunk


TOKEN = re.compile(r"[A-Za-z0-9$%./+-]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in TOKEN.findall(text):
        token = raw.lower().strip(".$%/+-")
        if token:
            tokens.append(token)
    return tokens


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.corpus = [tokenize(chunk.text) for chunk in chunks]
        self.model = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.model or not query.strip():
            return []
        query_tokens = tokenize(query)
        scores = self.model.get_scores(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        query_set = set(query_tokens)
        hits: list[tuple[int, float]] = []
        for idx, score in ranked:
            overlap = query_set & set(self.corpus[idx])
            if score > 0 or overlap:
                hits.append((idx, float(score)))
            if len(hits) >= k:
                break
        return hits
