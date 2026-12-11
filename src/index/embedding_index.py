"""Brute-force cosine embedding index for small N (hundreds)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

PathLike = Union[str, Path]


@dataclass
class EmbeddingIndex:
    """Stores gallery embeddings + metadata rows aligned by index."""

    embeddings: np.ndarray
    item_ids: List[str]
    image_paths: List[str]
    roles: List[str] = field(default_factory=list)
    hard_groups: List[str] = field(default_factory=list)
    metric: str = "cosine"

    def __post_init__(self) -> None:
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
        n = len(self.item_ids)
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != n:
            raise ValueError("embeddings shape must be (N, D) matching item_ids")
        if len(self.image_paths) != n:
            raise ValueError("image_paths length must match item_ids")
        if not self.roles:
            self.roles = [""] * n
        if not self.hard_groups:
            self.hard_groups = [""] * n

    @property
    def gallery_size(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.size else 0

    def search(self, query: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, scores) for top-k cosine (or L2) neighbors.

        query: (D,) or (Q, D)
        """
        q = np.asarray(query, dtype=np.float32)
        single = q.ndim == 1
        if single:
            q = q[None, :]
        if self.metric == "cosine":
            # assume L2-normalized embeddings → cosine = dot
            scores = q @ self.embeddings.T
        elif self.metric == "l2":
            # negative distance so higher is better
            diff = q[:, None, :] - self.embeddings[None, :, :]
            scores = -np.sqrt(np.sum(diff * diff, axis=-1))
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        k_eff = min(k, self.gallery_size)
        # argpartition then sort the top-k slice
        part = np.argpartition(-scores, kth=k_eff - 1, axis=1)[:, :k_eff]
        top_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-top_scores, axis=1)
        indices = np.take_along_axis(part, order, axis=1)
        ranked_scores = np.take_along_axis(top_scores, order, axis=1)
        if single:
            return indices[0], ranked_scores[0]
        return indices, ranked_scores

    def extend(self, other: "EmbeddingIndex") -> None:
        """Append another index with the same embedding size."""
        if other.gallery_size == 0:
            return
        if self.gallery_size and other.dim != self.dim:
            raise ValueError(f"Cannot append dim {other.dim} onto dim {self.dim}")
        extra = np.asarray(other.embeddings, dtype=np.float32)
        if self.gallery_size == 0:
            self.embeddings = extra
        else:
            self.embeddings = np.concatenate([self.embeddings, extra], axis=0)
        self.item_ids.extend(other.item_ids)
        self.image_paths.extend(other.image_paths)
        self.roles.extend(other.roles)
        self.hard_groups.extend(other.hard_groups)

    def subset(self, indices: Sequence[int]) -> "EmbeddingIndex":
        idx = list(indices)
        return EmbeddingIndex(
            embeddings=self.embeddings[idx],
            item_ids=[self.item_ids[i] for i in idx],
            image_paths=[self.image_paths[i] for i in idx],
            roles=[self.roles[i] for i in idx],
            hard_groups=[self.hard_groups[i] for i in idx],
            metric=self.metric,
        )

    def save(self, path: PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            item_ids=np.array(self.item_ids, dtype=object),
            image_paths=np.array(self.image_paths, dtype=object),
            roles=np.array(self.roles, dtype=object),
            hard_groups=np.array(self.hard_groups, dtype=object),
            metric=np.array(self.metric),
        )

    @classmethod
    def load(cls, path: PathLike) -> "EmbeddingIndex":
        data = np.load(path, allow_pickle=True)
        return cls(
            embeddings=data["embeddings"],
            item_ids=[str(x) for x in data["item_ids"].tolist()],
            image_paths=[str(x) for x in data["image_paths"].tolist()],
            roles=[str(x) for x in data["roles"].tolist()],
            hard_groups=[str(x) for x in data["hard_groups"].tolist()],
            metric=str(data["metric"]),
        )
