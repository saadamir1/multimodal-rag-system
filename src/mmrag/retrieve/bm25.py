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

    def doc_freq(self, token: str) -> int:
        return sum(token in doc for doc in self.corpus)

    def rare_tokens(self, query: str, max_ratio: float = 0.05) -> list[str]:
        n = max(len(self.corpus), 1)
        rare = []
        for token in tokenize(query):
            if len(token) < 4:
                continue
            df = self.doc_freq(token)
            cutoff = max(1, int(max_ratio * n))
            acronym = token.upper() in query and token.isalpha() and len(token) >= 3
            if 0 < df and (df <= cutoff or acronym):
                rare.append(token)
        return rare

    def missing_tokens(self, query: str) -> list[str]:
        missing = []
        for token in tokenize(query):
            if len(token) >= 4 and self.doc_freq(token) == 0:
                missing.append(token)
        return missing

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.model or not query.strip():
            return []
        query_tokens = tokenize(query)
        scores = self.model.get_scores(query_tokens)
        rare = set(self.rare_tokens(query))
        rescored = []
        query_set = set(query_tokens)
        for idx, score in enumerate(scores):
            overlap = query_set & set(self.corpus[idx])
            if score <= 0 and not overlap:
                continue
            bonus = 8.0 * len(rare & set(self.corpus[idx]))
            rescored.append((idx, float(score) + bonus))
        rescored.sort(key=lambda item: item[1], reverse=True)
        return rescored[:k]
