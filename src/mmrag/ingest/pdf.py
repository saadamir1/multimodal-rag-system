from __future__ import annotations

from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF 1.24 still exposes fitz
    import fitz

from mmrag.ingest.chunk import chunk_document
from mmrag.types import Chunk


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


def parse_pdf(path: Path, image_dir: Path | None = None) -> list[dict]:
    doc = fitz.open(path)
    pages: list[dict] = []
    try:
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            tables = []
            try:
                found = page.find_tables()
                for table_index, table in enumerate(found.tables, start=1):
                    rows = table.extract() or []
                    clean_rows = [[("" if cell is None else str(cell)).strip() for cell in row] for row in rows]
                    if clean_rows:
                        tables.append(
                            {
                                "caption": f"{path.stem} table {table_index} on page {index}",
                                "rows": clean_rows,
                            }
                        )
            except Exception:
                tables = []
            images = []
            if image_dir is not None:
                image_dir.mkdir(parents=True, exist_ok=True)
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
                        "caption": f"Figure from {path.name}, page {index}",
                        "ocr": _ocr_image(image_bytes) if image_bytes else "",
                    }
                )
            pages.append({"page": index, "text": text, "tables": tables, "images": images})
    finally:
        doc.close()
    return pages


def ingest_pdf(path: Path, chunk_size: int, overlap: int, image_dir: Path | None = None) -> list[Chunk]:
    pages = parse_pdf(path, image_dir=image_dir)
    return chunk_document(
        doc_id=path.stem,
        source_path=str(path),
        pages=pages,
        chunk_size=chunk_size,
        overlap=overlap,
    )
