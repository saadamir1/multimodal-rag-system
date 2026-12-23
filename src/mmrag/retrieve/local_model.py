from __future__ import annotations

import os
from pathlib import Path


def _hub_roots() -> list[Path]:
    roots: list[Path] = []
    for key in ("HUGGINGFACE_HUB_CACHE", "HF_HOME", "SENTENCE_TRANSFORMERS_HOME", "TRANSFORMERS_CACHE"):
        value = os.getenv(key)
        if not value:
            continue
        path = Path(value)
        roots.append(path)
        roots.append(path / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    out: list[Path] = []
    for root in roots:
        resolved = root.resolve() if root.exists() else root
        if resolved not in seen:
            seen.add(resolved)
            out.append(root)
    return out


def _slugs(model_name: str) -> list[str]:
    slug = "models--" + model_name.replace("/", "--")
    variants = [slug]
    if "MiniLM-L-6" in slug:
        variants.append(slug.replace("MiniLM-L-6", "MiniLM-L6"))
    if "MiniLM-L6" in slug and "MiniLM-L-6" not in slug:
        variants.append(slug.replace("MiniLM-L6", "MiniLM-L-6"))
    return variants


def _snapshot_ready(snapshot: Path) -> bool:
    if not snapshot.is_dir():
        return False
    weights = list(snapshot.glob("*.safetensors")) + list(snapshot.glob("pytorch_model.bin"))
    if not weights:
        return False
    for path in weights:
        minimum = 600_000_000 if path.name == "pytorch_model.bin" and path.stat().st_size > 50_000_000 else 1_000_000
        if path.stat().st_size < minimum:
            return False
    return True


def resolve_model(model_name: str) -> str:
    direct = Path(model_name)
    if direct.exists():
        return str(direct)
    for root in _hub_roots():
        for slug in _slugs(model_name):
            repo = root / slug
            refs = repo / "refs" / "main"
            candidates: list[Path] = []
            if refs.exists():
                sha = refs.read_text(encoding="utf-8").strip()
                if sha:
                    candidates.append(repo / "snapshots" / sha)
            snapshots = repo / "snapshots"
            if snapshots.is_dir():
                candidates.extend(sorted(snapshots.iterdir()))
            for snapshot in candidates:
                if _snapshot_ready(snapshot):
                    return str(snapshot)
    return model_name
