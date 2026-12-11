"""Shared retrieve API for ResNet-50 and CLIP encoders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from PIL import Image

from ..encoders.base import ImageEncoder
from ..index.embedding_index import EmbeddingIndex

PathLike = Union[str, Path]


@dataclass
class RetrievalResult:
    query_path: str
    gallery_size: int
    ranked_item_ids: List[str]
    ranked_paths: List[str]
    scores: List[float]
    ranked_roles: List[str]
    ranked_hard_groups: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_path": self.query_path,
            "gallery_size": self.gallery_size,
            "ranked_item_ids": self.ranked_item_ids,
            "ranked_paths": self.ranked_paths,
            "scores": self.scores,
            "ranked_roles": self.ranked_roles,
            "ranked_hard_groups": self.ranked_hard_groups,
        }


class Retriever:
    """Encode query → cosine NN over gallery index. Same API for all encoders."""

    def __init__(self, encoder: ImageEncoder, index: EmbeddingIndex):
        self.encoder = encoder
        self.index = index

    @property
    def gallery_size(self) -> int:
        return self.index.gallery_size

    def build_index_from_manifest(
        self,
        manifest: pd.DataFrame,
        root: PathLike = ".",
        batch_size: int = 8,
        gallery_splits: Optional[Sequence[str]] = None,
    ) -> EmbeddingIndex:
        """Embed gallery rows from a manifest and replace self.index."""
        gallery_splits = list(gallery_splits or ["gallery"])
        df = manifest[manifest["split"].isin(gallery_splits)].reset_index(drop=True)
        root = Path(root)
        paths = [str(root / p) for p in df["image_path"].tolist()]
        embs = self.encoder.encode_paths(paths, batch_size=batch_size)
        self.index = EmbeddingIndex(
            embeddings=embs,
            item_ids=df["item_id"].astype(str).tolist(),
            image_paths=df["image_path"].astype(str).tolist(),
            roles=df.get("role", pd.Series([""] * len(df))).astype(str).tolist(),
            hard_groups=df.get("hard_group", pd.Series([""] * len(df))).fillna("").astype(str).tolist(),
            metric="cosine",
        )
        return self.index

    def _pack(self, query_path: str, indices: np.ndarray, scores: np.ndarray) -> RetrievalResult:
        return RetrievalResult(
            query_path=query_path,
            gallery_size=self.gallery_size,
            ranked_item_ids=[self.index.item_ids[i] for i in indices],
            ranked_paths=[self.index.image_paths[i] for i in indices],
            scores=[float(s) for s in scores],
            ranked_roles=[self.index.roles[i] for i in indices],
            ranked_hard_groups=[self.index.hard_groups[i] for i in indices],
        )

    def retrieve(self, query_path: PathLike, k: int = 3) -> RetrievalResult:
        query_path = Path(query_path)
        q = self.encoder.encode_one(query_path)
        indices, scores = self.index.search(q, k=k)
        return self._pack(str(query_path), indices, scores)

    def retrieve_image(self, image: Image.Image, k: int = 3, query_path: str = "<image>") -> RetrievalResult:
        """Rank a found-item photo that is already loaded in memory."""
        q = self.encoder.encode_pil([image.convert("RGB")])[0]
        indices, scores = self.index.search(q, k=k)
        return self._pack(query_path, indices, scores)

    def retrieve_batch(self, query_paths: Sequence[PathLike], k: int = 3) -> List[RetrievalResult]:
        return [self.retrieve(p, k=k) for p in query_paths]
