"""Manifest loading and simple split helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]

REQUIRED_COLS = ("item_id", "image_path", "split", "role")


def load_manifest(path: PathLike) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".jsonl", ".json"}:
        df = pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    else:
        raise ValueError(f"Unsupported manifest format: {path.suffix}")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing columns: {missing}")
    if "hard_group" not in df.columns:
        df["hard_group"] = ""
    df["hard_group"] = df["hard_group"].fillna("")
    return df


def gallery_frame(df: pd.DataFrame, splits: Optional[Sequence[str]] = None) -> pd.DataFrame:
    splits = list(splits or ["gallery"])
    return df[df["split"].isin(splits)].reset_index(drop=True)


def query_frame(df: pd.DataFrame, splits: Optional[Sequence[str]] = None) -> pd.DataFrame:
    splits = list(splits or ["val", "test"])
    return df[df["split"].isin(splits)].reset_index(drop=True)


def item_level_holdout(
    df: pd.DataFrame,
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign item_ids to gallery/val/test (no item spans multiple splits).

    Photos of holdout items become queries; remaining items stay in gallery.
    For multi-photo items kept in gallery, one photo can later be moved to query
    manually — this helper only does item-level assignment.
    """
    rng = np.random.default_rng(seed)
    items = df["item_id"].unique()
    rng.shuffle(items)
    n = len(items)
    n_test = max(1, int(round(n * test_frac))) if n else 0
    n_val = max(0, int(round(n * val_frac))) if n else 0
    test_ids = set(items[:n_test])
    val_ids = set(items[n_test : n_test + n_val])
    out = df.copy()

    def _split(item_id: str) -> str:
        if item_id in test_ids:
            return "test"
        if item_id in val_ids:
            return "val"
        return "gallery"

    out["split"] = out["item_id"].map(_split)
    return out
