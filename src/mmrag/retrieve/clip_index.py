from __future__ import annotations

from pathlib import Path

import numpy as np

from mmrag.retrieve.local_model import resolve_model
from mmrag.types import Chunk


def _as_tensor(features):
    if hasattr(features, "pooler_output") and features.pooler_output is not None:
        return features.pooler_output
    return features


class ClipIndex:
    def __init__(self, chunks: list[Chunk], model_name: str):
        self.chunks = [chunk for chunk in chunks if chunk.kind == "image" and chunk.image_path]
        self.model_name = model_name
        self.matrix = np.zeros((0, 1), dtype=np.float32)
        self._model = None
        self._processor = None
        if self.chunks:
            self._load()
            self.matrix = self._encode_images([chunk.image_path for chunk in self.chunks])

    def _load(self) -> None:
        from transformers import CLIPModel, CLIPProcessor

        local = resolve_model(self.model_name)
        self._model = CLIPModel.from_pretrained(local)
        self._processor = CLIPProcessor.from_pretrained(local)
        self._model.eval()

    def _encode_images(self, paths: list[str]) -> np.ndarray:
        import torch
        from PIL import Image

        images = [Image.open(path).convert("RGB") for path in paths]
        inputs = self._processor(images=images, return_tensors="pt")
        with torch.no_grad():
            feats = _as_tensor(self._model.get_image_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self.chunks or self._model is None:
            return []
        import torch

        inputs = self._processor(text=[query], return_tensors="pt", padding=True)
        with torch.no_grad():
            feats = _as_tensor(self._model.get_text_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        query_vec = feats.cpu().numpy().astype(np.float32)[0]
        scores = self.matrix @ query_vec
        ranked = np.argsort(-scores)[:k]
        return [(self.chunks[int(idx)].chunk_id, float(scores[idx])) for idx in ranked if Path(self.chunks[int(idx)].image_path).exists()]
