from __future__ import annotations

import hashlib
import re

from mmrag.types import Chunk, ChunkKind


HEADING = re.compile(r"^(?:[0-9]+(?:\.[0-9]+)*\s+\S.{0,50}|[A-Z][A-Za-z0-9 /,&-]{8,60})$")
CAPTION_LINE = re.compile(r"^(?:fig(?:ure)?\.?\s*\d+|table\s+\d+)\b.*", re.I)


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


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []
    for line in (text or "").splitlines():
        candidate = line.strip()
        if candidate and HEADING.match(candidate) and 1 < len(candidate.split()) <= 12:
            if buf:
                sections.append((heading, "\n".join(buf)))
            heading = candidate
            buf = [candidate]
        else:
            buf.append(line)
    if buf:
        sections.append((heading, "\n".join(buf)))
    return [(head, body) for head, body in sections if body.strip()]


def is_front_matter(text: str) -> bool:
    lowered = (text or "").lower()
    if "table of contents" in lowered or "list of figures" in lowered or "list of tables" in lowered:
        return True
    return (text or "").count("...") >= 3 or (text or "").count("…") >= 3


def caption_lines(text: str) -> list[str]:
    found: list[str] = []
    for line in (text or "").splitlines():
        candidate = re.sub(r"\s+", " ", line).strip()
        if candidate and CAPTION_LINE.match(candidate) and len(candidate) > 8:
            found.append(candidate)
    return found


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


def table_row_facts(rows: list[list[str]], caption: str) -> list[str]:
    if len(rows) < 2:
        return []
    header = [(cell or "").strip() or f"col{idx}" for idx, cell in enumerate(rows[0], start=1)]
    facts = []
    for row in rows[1:]:
        cells = [(cell or "").strip() for cell in row]
        if not any(cells):
            continue
        pairs = []
        for idx, value in enumerate(cells):
            if not value:
                continue
            key = header[idx] if idx < len(header) else f"col{idx + 1}"
            pairs.append(f"{key}: {value}")
        if pairs:
            prefix = f"{caption}. " if caption else ""
            facts.append(prefix + "; ".join(pairs))
    return facts


def _with_parent(text: str, section: str, parent_id: str) -> str:
    lead = section.strip()
    body = text.strip()
    if lead and lead not in body[: len(lead) + 2]:
        return f"{lead}\n{body}"
    return body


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
        page_text = page.get("text") or ""
        parent_id = f"{doc_id}:p{page_no}"
        page_section = guess_section(page_text)
        captions = caption_lines(page_text) or list(page.get("captions") or [])

        for caption in captions:
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc_id, page_no, "caption", caption, ordinal),
                    doc_id=doc_id,
                    source_path=source_path,
                    page=page_no,
                    kind="caption",
                    text=caption,
                    section=page_section or caption,
                    extra={"parent_id": parent_id},
                )
            )
            ordinal += 1

        sections = split_sections(page_text) or [(page_section, page_text)]
        for section, body in sections:
            for piece in split_text(body, chunk_size, overlap):
                text = _with_parent(piece, section, parent_id)
                lowered = text.lower()
                keep_id = any(token in lowered for token in ("nist ai 100-1", "nist ai 600-1", "nist cswp 29"))
                if len(text) < 80 and not keep_id:
                    continue
                if is_front_matter(text):
                    continue
                if "how to cite this nist" in lowered:
                    continue
                if "publication is available free of charge" in lowered and not keep_id:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=_chunk_id(doc_id, page_no, "text", text, ordinal),
                        doc_id=doc_id,
                        source_path=source_path,
                        page=page_no,
                        kind="text",
                        text=text,
                        section=section or page_section,
                        extra={"parent_id": parent_id},
                    )
                )
                ordinal += 1

        for table in page.get("tables") or []:
            caption = table.get("caption") or f"Table on page {page_no}"
            rows = table.get("rows") or []
            preview = caption + " " + " ".join(" ".join(row) for row in rows[:3])
            if is_front_matter(preview):
                continue
            for piece in table_row_groups(rows, caption):
                chunks.append(
                    Chunk(
                        chunk_id=_chunk_id(doc_id, page_no, "table", piece, ordinal),
                        doc_id=doc_id,
                        source_path=source_path,
                        page=page_no,
                        kind="table",
                        text=piece,
                        section=page_section or caption,
                        extra={"parent_id": parent_id},
                    )
                )
                ordinal += 1
            for fact in table_row_facts(rows, caption):
                chunks.append(
                    Chunk(
                        chunk_id=_chunk_id(doc_id, page_no, "table", fact, ordinal),
                        doc_id=doc_id,
                        source_path=source_path,
                        page=page_no,
                        kind="table",
                        text=fact,
                        section=page_section or caption,
                        extra={"parent_id": parent_id, "row": True},
                    )
                )
                ordinal += 1

        nearby = " ".join(captions[:3])
        for image in page.get("images") or []:
            caption = image.get("caption") or nearby or image.get("ocr") or f"Image on page {page_no}"
            text = caption if not image.get("ocr") else f"{caption}\n{image['ocr']}"
            if nearby and nearby not in text:
                text = f"{text}\n{nearby}"
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc_id, page_no, "image", text, ordinal),
                    doc_id=doc_id,
                    source_path=source_path,
                    page=page_no,
                    kind="image",
                    text=text,
                    section=page_section or caption,
                    image_path=image.get("path") or "",
                    extra={"parent_id": parent_id},
                )
            )
            ordinal += 1
    return chunks


def kind_label(kind: ChunkKind) -> str:
    return {"text": "Text", "table": "Table", "image": "Image", "caption": "Caption"}[kind]
