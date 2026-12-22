from __future__ import annotations

import hashlib
import re

from mmrag.types import Chunk, ChunkKind


HEADING = re.compile(r"^(?:[A-Z][A-Za-z0-9 /,&-]{2,60}|[0-9]+(?:\.[0-9]+)*\s+\S.{0,50})$")


def _chunk_id(doc_id: str, page: int, kind: str, text: str, ordinal: int) -> str:
    digest = hashlib.sha1(f"{doc_id}|{page}|{kind}|{ordinal}|{text[:80]}".encode("utf-8")).hexdigest()
    return digest[:16]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= size:
        return [clean]
    parts: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + size)
        if end < len(clean):
            cut = clean.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        parts.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return [part for part in parts if part]


def guess_section(text: str) -> str:
    for line in text.splitlines():
        candidate = line.strip()
        if candidate and HEADING.match(candidate) and len(candidate.split()) <= 10:
            return candidate
    return ""


def table_to_markdown(rows: list[list[str]], caption: str = "") -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    norm = [[(cell or "").strip() for cell in row] + [""] * (width - len(row)) for row in rows]
    header = norm[0]
    body = norm[1:] or [[""] * width]
    lines = []
    if caption:
        lines.append(caption)
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def table_row_groups(rows: list[list[str]], caption: str, group_size: int = 8) -> list[str]:
    if not rows:
        return []
    header = rows[0]
    body = rows[1:]
    if len(body) <= group_size:
        return [table_to_markdown(rows, caption)]
    chunks = []
    for start in range(0, len(body), group_size):
        group = [header] + body[start : start + group_size]
        chunks.append(table_to_markdown(group, caption))
    return chunks


def chunk_document(
    *,
    doc_id: str,
    source_path: str,
    pages: list[dict],
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    for page in pages:
        page_no = int(page["page"])
        section = guess_section(page.get("text") or "")
        for piece in split_text(page.get("text") or "", chunk_size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc_id, page_no, "text", piece, ordinal),
                    doc_id=doc_id,
                    source_path=source_path,
                    page=page_no,
                    kind="text",
                    text=piece,
                    section=section,
                )
            )
            ordinal += 1
        for table in page.get("tables") or []:
            caption = table.get("caption") or f"Table on page {page_no}"
            for piece in table_row_groups(table.get("rows") or [], caption):
                chunks.append(
                    Chunk(
                        chunk_id=_chunk_id(doc_id, page_no, "table", piece, ordinal),
                        doc_id=doc_id,
                        source_path=source_path,
                        page=page_no,
                        kind="table",
                        text=piece,
                        section=section or caption,
                    )
                )
                ordinal += 1
        for image in page.get("images") or []:
            caption = image.get("caption") or image.get("ocr") or f"Image on page {page_no}"
            text = caption if not image.get("ocr") else f"{caption}\n{image['ocr']}"
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc_id, page_no, "image", text, ordinal),
                    doc_id=doc_id,
                    source_path=source_path,
                    page=page_no,
                    kind="image",
                    text=text,
                    section=section,
                    image_path=image.get("path") or "",
                )
            )
            ordinal += 1
    return chunks


def kind_label(kind: ChunkKind) -> str:
    return {"text": "Text", "table": "Table", "image": "Image"}[kind]
