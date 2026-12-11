"""Shared encoder interface for gallery + query embedding."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List, Sequence, Union

import numpy as np
from PIL import Image

PathLike = Union[str, Path]


class ImageEncoder(ABC):
    """Encode images to L2-normalized float32 vectors (by default)."""

    name: str = "base"

    def __init__(self, device: str = "cpu", l2_normalize: bool = True):
        self.device = device
        self.l2_normalize = l2_normalize

    @abstractmethod
    def encode_pil(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Return (B, D) float32 embeddings."""

    def encode_paths(self, paths: Sequence[PathLike], batch_size: int = 8) -> np.ndarray:
        paths = list(paths)
        if not paths:
            return np.zeros((0, 0), dtype=np.float32)
        chunks: List[np.ndarray] = []
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            chunks.append(self.encode_pil(images))
        return np.concatenate(chunks, axis=0)

    def encode_one(self, path: PathLike) -> np.ndarray:
        return self.encode_paths([path])[0]

    @staticmethod
    def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.maximum(norms, eps)).astype(np.float32)
