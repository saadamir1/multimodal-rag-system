from __future__ import annotations

import re

from mmrag.types import Hit

CITE = re.compile(r"\[source:([A-Za-z0-9_-]+)\]")


def citation_ids(text: str) -> list[str]:
    return CITE.findall(text)


def format_sources(hits: list[Hit]) -> str:
    lines = []
    for hit in hits:
        cite = hit.citation()
        lines.append(
            f"[source:{hit.chunk.chunk_id}] {cite['doc_id']} p.{cite['page']} ({cite['kind']})\n{hit.chunk.text}"
        )
    return "\n\n".join(lines)


def validate_citations(answer: str, hits: list[Hit]) -> dict:
    allowed = {hit.chunk.chunk_id for hit in hits}
    found = citation_ids(answer)
    unknown = [chunk_id for chunk_id in found if chunk_id not in allowed]
    return {
        "cited": found,
        "unknown": unknown,
        "ok": bool(found) and not unknown,
        "coverage": (len(set(found) & allowed) / max(len(allowed), 1)),
    }
