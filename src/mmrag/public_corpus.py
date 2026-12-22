from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from mmrag.config import ROOT

PUBLIC_DIR = ROOT / "data" / "public"

# US government works. Credit NIST. Do not replace with generated sample PDFs.
PUBLIC_DOCS = (
    {
        "filename": "nist-ai-rmf-1.0.pdf",
        "title": "NIST AI Risk Management Framework (AI RMF 1.0)",
        "id": "NIST AI 100-1",
        "url": "https://nvlpubs.nist.gov/nistpubs/AI/NIST.AI.100-1.pdf",
        "doi": "https://doi.org/10.6028/NIST.AI.100-1",
        "published": "January 2023",
        "meta": "NIST AI 100-1 is the publication number of the AI RMF 1.0, the Artificial Intelligence Risk Management Framework, published January 2023.",
    },
    {
        "filename": "nist-csf-2.0.pdf",
        "title": "NIST Cybersecurity Framework (CSF) 2.0",
        "id": "NIST CSWP 29",
        "url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "doi": "https://doi.org/10.6028/NIST.CSWP.29",
        "published": "February 26, 2024",
        "meta": "NIST CSWP 29 is the publication number of CSF 2.0. The NIST Cybersecurity Framework CSF 2.0 was published February 26, 2024.",
    },
    {
        "filename": "nist-ai-600-1.pdf",
        "title": "NIST AI RMF Generative AI Profile",
        "id": "NIST AI 600-1",
        "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
        "doi": "https://doi.org/10.6028/NIST.AI.600-1",
        "published": "July 2024",
        "meta": "NIST AI 600-1 is the publication number of the Generative AI Profile, published July 2024.",
    },
)


def meta_for_pdf(path: Path) -> str:
    for item in PUBLIC_DOCS:
        if item["filename"] == path.name:
            return item["meta"]
    return ""


def public_pdf_paths(folder: Path | None = None) -> list[Path]:
    root = folder or PUBLIC_DIR
    return [root / item["filename"] for item in PUBLIC_DOCS]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "mmrag-public-corpus/2.1"})
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    if tmp.stat().st_size < 10_000 or tmp.read_bytes()[:4] != b"%PDF":
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download did not look like a PDF: {url}")
    tmp.replace(dest)


def ensure_public_corpus(folder: Path | None = None) -> list[Path]:
    root = folder or PUBLIC_DIR
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for item in PUBLIC_DOCS:
        dest = root / item["filename"]
        if not dest.exists() or dest.stat().st_size < 10_000:
            _download(item["url"], dest)
        paths.append(dest)
    return paths
