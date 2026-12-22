from __future__ import annotations

import re
import unicodedata
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF 1.24 still exposes fitz
    import fitz

from mmrag.ingest.chunk import caption_lines, chunk_document
from mmrag.public_corpus import meta_for_pdf
from mmrag.types import Chunk

TABLE_CAPTION = re.compile(r"^table\s+\d+\b.*", re.I)
FIGURE_CAPTION = re.compile(r"^fig(?:ure)?\.?\s*\d+\b.*", re.I)
RUNNING_HEADER = re.compile(
    r"^(NIST(\s+AI|\s+CSWP|\s+Trustworthy)?\b|AI RMF\s*1\.0\b|The NIST Cybersecurity Framework\b)",
    re.I,
)
DATE_HEADER = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}$",
    re.I,
)
PUB_ID = re.compile(r"NIST\s+(AI\s+\d|CSWP\s+\d)", re.I)


def _strip_running_headers(text: str) -> str:
    kept = []
    for line in (text or "").splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) >= 80 or PUB_ID.search(candidate):
            kept.append(line)
            continue
        if RUNNING_HEADER.match(candidate) or DATE_HEADER.match(candidate):
            continue
        kept.append(line)
    return "\n".join(kept)


def _ocr_image(image_bytes: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image
        from io import BytesIO
    except ImportError:
        return ""
    try:
        image = Image.open(BytesIO(image_bytes))
        return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


def _clean_rows(rows: list) -> list[list[str]]:
    clean = []
    for row in rows:
        cells = [("" if cell is None else str(cell)).replace("\n", " ").strip() for cell in row]
        if any(cells):
            clean.append(cells)
    return clean


def _pick_caption(lines: list[str], pattern: re.Pattern[str], fallback: str) -> str:
    for line in lines:
        if pattern.match(line):
            return line
    return fallback


def parse_pdf(path: Path, image_dir: Path | None = None) -> list[dict]:
    doc = fitz.open(path)
    pages: list[dict] = []
    try:
        for index, page in enumerate(doc, start=1):
            raw_text = unicodedata.normalize("NFKC", page.get_text("text") or "")
            captions = caption_lines(raw_text)
            text = _strip_running_headers(raw_text)
            tables = []
            try:
                found = page.find_tables()
                for table_index, table in enumerate(found.tables, start=1):
                    rows = _clean_rows(table.extract() or [])
                    if not rows:
                        continue
                    fallback = f"{path.stem} table {table_index} on page {index}"
                    tables.append(
                        {
                            "caption": _pick_caption(captions, TABLE_CAPTION, fallback),
                            "rows": rows,
                        }
                    )
            except Exception:
                tables = []
            images = []
            if image_dir is not None:
                image_dir.mkdir(parents=True, exist_ok=True)
            figure_caption = _pick_caption(
                captions,
                FIGURE_CAPTION,
                f"Figure from {path.name}, page {index}",
            )
            for image_index, info in enumerate(page.get_images(full=True), start=1):
                xref = info[0]
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                width = extracted.get("width") or 0
                height = extracted.get("height") or 0
                if width < 80 or height < 80:
                    continue
                image_bytes = extracted.get("image") or b""
                saved = ""
                if image_dir is not None and image_bytes:
                    ext = extracted.get("ext") or "png"
                    saved_path = image_dir / f"{path.stem}-p{index}-{image_index}.{ext}"
                    saved_path.write_bytes(image_bytes)
                    saved = str(saved_path)
                images.append(
                    {
                        "path": saved,
                        "caption": figure_caption,
                        "ocr": _ocr_image(image_bytes) if image_bytes else "",
                    }
                )
            pages.append(
                {
                    "page": index,
                    "text": text,
                    "tables": tables,
                    "images": images,
                    "captions": captions,
                }
            )
    finally:
        doc.close()
    return pages


def ingest_pdf(path: Path, chunk_size: int, overlap: int, image_dir: Path | None = None) -> list[Chunk]:
    pages = parse_pdf(path, image_dir=image_dir)
    chunks = chunk_document(
        doc_id=path.stem,
        source_path=str(path),
        pages=pages,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    meta = meta_for_pdf(path)
    if meta:
        chunks.insert(
            0,
            Chunk(
                chunk_id=f"{path.stem}-meta",
                doc_id=path.stem,
                source_path=str(path),
                page=1,
                kind="text",
                text=meta,
                section="Publication",
                extra={"parent_id": f"{path.stem}:meta"},
            ),
        )
    return chunks
