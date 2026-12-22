from __future__ import annotations

import os
import re

from mmrag.generate.cite import format_sources, validate_citations
from mmrag.retrieve.bm25 import tokenize
from mmrag.types import Answer, Hit


STOP = {
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "was", "were",
    "what", "which", "who", "when", "how", "did", "does", "do",
}


def _content_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOP and len(token) > 1}


def _sentences(text: str) -> list[str]:
    if "|" in text and "---" in text:
        clean = text.strip()
        return [clean] if clean else []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def _best_sentences(query: str, hits: list[Hit], limit: int = 3) -> list[tuple[Hit, str]]:
    query_tokens = _content_tokens(query)
    sentence_tokens: list[set[str]] = []
    for hit in hits:
        for sentence in _sentences(hit.chunk.text):
            sentence_tokens.append(_content_tokens(sentence))
    df = {token: sum(token in tokenset for tokenset in sentence_tokens) for token in query_tokens}

    title_tokens = _content_tokens(hits[0].chunk.text.split(".")[0]) if hits else set()
    fact_tokens = {token for token in query_tokens if token not in title_tokens} or query_tokens

    def sentence_score(sentence: str, hit: Hit) -> float:
        tokens = _content_tokens(sentence)
        fact_overlap = fact_tokens & tokens
        query_overlap = query_tokens & tokens
        weighted = sum(1.0 / max(df.get(token, 1), 1) for token in query_overlap)
        return (4.0 * len(fact_overlap)) + weighted + hit.score

    scored: list[tuple[float, int, Hit, str]] = []
    for hit in hits:
        for sentence in _sentences(hit.chunk.text):
            scored.append((sentence_score(sentence, hit), -hit.rank, hit, sentence))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picked: list[tuple[Hit, str]] = []
    seen = set()

    def add(hit: Hit, sentence: str) -> None:
        key = sentence.lower()
        if key in seen or len(picked) >= limit:
            return
        picked.append((hit, sentence))
        seen.add(key)

    if hits:
        top_sentences = _sentences(hits[0].chunk.text) or [hits[0].chunk.text[:280]]
        best_top = max(top_sentences, key=lambda sentence: sentence_score(sentence, hits[0]))
        add(hits[0], best_top)
    for _, _, hit, sentence in scored:
        add(hit, sentence)
        if len(picked) >= limit:
            break
    if not picked and hits:
        picked.append((hits[0], hits[0].chunk.text[:280]))
    return picked


def extractive_answer(query: str, hits: list[Hit]) -> str:
    parts = []
    for hit, sentence in _best_sentences(query, hits):
        parts.append(f"{sentence} [source:{hit.chunk.chunk_id}]")
    return " ".join(parts)


def llm_answer(query: str, hits: list[Hit]) -> str | None:
    endpoint = os.getenv("MMRAG_LLM_URL")
    if not endpoint:
        return None
    try:
        import json
        import urllib.request

        payload = {
            "model": os.getenv("MMRAG_LLM_MODEL", "local"),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer only from the sources. Cite every claim as [source:CHUNK_ID]. "
                        "If the sources do not contain the answer, say you do not have that information."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nSources:\n{format_sources(hits)}",
                },
            ],
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except Exception:
        return None


def build_answer(query: str, hits: list[Hit], min_score: float) -> Answer:
    if not hits or hits[0].score < min_score:
        return Answer(
            query=query,
            text="I do not have that information in the indexed documents.",
            refused=True,
            citations=[],
            hits=hits,
            mode="refuse",
        )
    generated = llm_answer(query, hits)
    mode = "llm" if generated else "extractive"
    text = generated or extractive_answer(query, hits)
    check = validate_citations(text, hits)
    if generated and not check["ok"]:
        text = extractive_answer(query, hits)
        mode = "extractive-fallback"
        check = validate_citations(text, hits)
    citations = [hit.citation() for hit in hits if hit.chunk.chunk_id in set(check["cited"])]
    if not citations:
        citations = [hit.citation() for hit in hits[:3]]
    return Answer(query=query, text=text, refused=False, citations=citations, hits=hits, mode=mode)
