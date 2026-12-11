"""Search the saved gallery index with a pretrained encoder.

The encoders stay at their public weights. This module only embeds a query
photo and ranks the gallery vectors already stored under artifacts/embeddings.
"""

from __future__ import annotations

import csv
import re
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from PIL import Image

from .config import load_config
from .encoders import build_encoder
from .index import EmbeddingIndex
from .retrieve import Retriever
from .retrieve.metadata_filter import RankedHit, apply_metadata_filter
from .splits import load_manifest, query_frame

ROOT = Path(__file__).resolve().parents[1]

_SUBMISSION_FIELDS = [
    "item_id",
    "image_path",
    "split",
    "role",
    "hard_group",
    "text",
    "category",
    "location",
    "date",
    "source",
    "source_url",
    "license",
    "notes",
]

MODEL_LABELS = {
    "resnet50": "ResNet-50 (ImageNet)",
    "clip": "CLIP ViT-B/32",
}


@dataclass
class Hit:
    rank: int
    score: float
    item_id: str
    rel_path: str
    abs_path: str
    role: str
    hard_group: str
    category: str
    text: str
    location: str
    found_on: str
    matched: bool

    @property
    def caption(self) -> str:
        bits = [f"#{self.rank}  {self.score:.3f}"]
        if self.category:
            bits.append(self.category)
        if self.hard_group:
            bits.append(self.hard_group.replace("_", " "))
        if self.role == "found":
            bits.append("added by someone")
        if self.location:
            bits.append(f"Found at: {self.location}")
        if self.found_on:
            bits.append(f"Found on: {self.found_on}")
        if self.matched:
            bits.append("match")
        return " · ".join(bits)


@dataclass
class SearchOutput:
    model: str
    gallery_size: int
    hits: List[Hit] = field(default_factory=list)
    true_item_id: Optional[str] = None
    query_text: Optional[str] = None
    narrowed: Optional[str] = None

    @property
    def model_label(self) -> str:
        return MODEL_LABELS.get(self.model, self.model)

    def to_markdown(self) -> str:
        if self.query_text:
            lead = (
                f'**Text search** for "{self.query_text}" ranked **{self.gallery_size}** '
                "lost-item photos with CLIP."
            )
        else:
            lead = (
                f"**{self.model_label}** ranked **{self.gallery_size}** "
                "gallery photos by cosine similarity."
            )
        lines = [lead, ""]
        for hit in self.hits:
            bits = [f"**{hit.score:.3f}**"]
            if hit.category:
                bits.append(hit.category)
            if hit.hard_group:
                bits.append(hit.hard_group.replace("_", " "))
            bits.append(f"`{hit.item_id}`")
            if hit.role == "found":
                bits.append("added by someone")
            if hit.location:
                bits.append(f"Found at: {hit.location}")
            if hit.found_on:
                bits.append(f"Found on: {hit.found_on}")
            rank = f"**{hit.rank}.**" if hit.matched else f"{hit.rank}."
            lines.append(f"{rank} " + " · ".join(bits))
        if self.true_item_id:
            ranks = [h.rank for h in self.hits if h.matched]
            if ranks:
                lines.append("")
                lines.append(
                    f"Held-out item `{self.true_item_id}` is rank **{ranks[0]}**."
                )
            else:
                lines.append("")
                lines.append(
                    f"Held-out item `{self.true_item_id}` is outside this top-{len(self.hits)}."
                )
        if self.narrowed:
            lines.append("")
            lines.append(self.narrowed)
        return "\n".join(lines)


class DemoSearch:
    """Lazy-load encoders and search a precomputed gallery index."""

    def __init__(self, root: Optional[Path] = None, device: Optional[str] = None):
        self.root = Path(root or ROOT)
        self.cfg = load_config(self.root / "configs" / "default.yaml")
        self.device = device or self.cfg.get("device", "cpu")
        manifest_path = self.root / self.cfg["paths"]["manifest"]
        df = load_manifest(manifest_path)
        self.gallery_by_path: Dict[str, dict] = {}
        gallery = df[df["split"] == "gallery"]
        for _, row in gallery.iterrows():
            rel = str(row["image_path"]).replace("\\", "/")
            self.gallery_by_path[rel] = row.to_dict()
        self.query_by_path: Dict[str, dict] = {}
        for _, row in query_frame(df).iterrows():
            rel = str(row["image_path"]).replace("\\", "/")
            self.query_by_path[rel] = row.to_dict()

        embed_dir = self.root / self.cfg["paths"]["embeddings_dir"]
        self.indexes: Dict[str, EmbeddingIndex] = {}
        for name in ("resnet50", "clip"):
            path = embed_dir / f"gallery_{name}.npz"
            if path.exists():
                self.indexes[name] = EmbeddingIndex.load(path)
        if not self.indexes:
            raise FileNotFoundError(
                f"No gallery indexes in {embed_dir}. Run scripts/embed_gallery.py first."
            )
        self._encoders: Dict[str, object] = {}
        self._lock = threading.Lock()
        self.submissions_csv = self.root / "data" / "manifests" / "submissions_manifest.csv"
        self.submissions_dir = self.root / "data" / "gallery" / "submissions"
        self._submission_rows: List[dict] = []
        self._pending_submissions: Dict[str, List[dict]] = {}
        self.submission_indexes: Dict[str, EmbeddingIndex] = {}
        self._load_submissions()

    def available_models(self) -> List[str]:
        return [name for name in ("resnet50", "clip") if name in self.indexes]

    def gallery_size(self, model: str) -> int:
        return self.indexes[self._check_model(model)].gallery_size

    def sample_queries(self, limit: int = 8) -> List[dict]:
        """One held-out photo per hard group, then a few everyday categories."""
        picks: List[dict] = []
        seen_groups = set()
        seen_cats = set()

        def add(row: dict) -> None:
            rel = str(row["image_path"]).replace("\\", "/")
            path = self.root / rel
            if not path.is_file():
                return
            group = str(row.get("hard_group") or "")
            category = str(row.get("category") or "item")
            label_group = group.replace("_", " ") if group else str(row.get("role") or "query")
            picks.append(
                {
                    "label": f"{category} · {label_group} · {row.get('split', 'val')}",
                    "rel_path": rel,
                    "path": path,
                    "item_id": str(row["item_id"]),
                    "category": category,
                    "hard_group": group,
                }
            )

        ordered = sorted(
            self.query_by_path.values(),
            key=lambda row: (0 if str(row.get("source") or "") == "own_photo" else 1, str(row.get("item_id") or "")),
        )
        seen_items = set()
        for row in ordered:
            if str(row.get("source") or "") != "own_photo" or str(row.get("split")) != "val":
                continue
            item_id = str(row.get("item_id") or "")
            if not item_id or item_id in seen_items:
                continue
            before = len(picks)
            add(row)
            if len(picks) > before:
                seen_items.add(item_id)
                group = str(row.get("hard_group") or "")
                if group:
                    seen_groups.add(group)

        for row in ordered:
            group = str(row.get("hard_group") or "")
            if not group or group in seen_groups:
                continue
            if str(row.get("split")) != "val":
                continue
            before = len(picks)
            add(row)
            if len(picks) > before:
                seen_groups.add(group)

        for row in ordered:
            if len(picks) >= limit:
                break
            if str(row.get("item_id") or "") in seen_items:
                continue
            if str(row.get("role")) != "labeled" or str(row.get("split")) != "val":
                continue
            category = str(row.get("category") or "")
            if not category or category in seen_cats:
                continue
            before = len(picks)
            add(row)
            if len(picks) > before:
                seen_cats.add(category)
        return picks[:limit]

    def item_id_for_path(self, path: Union[str, Path]) -> Optional[str]:
        rel = self._rel(path)
        row = self.query_by_path.get(rel)
        if row is None:
            return None
        return str(row["item_id"])

    def preload(self, model: str) -> None:
        self._encoder(self._check_model(model))

    def search(
        self,
        image: Union[Image.Image, str, Path],
        model: str = "resnet50",
        k: int = 3,
        true_item_id: Optional[str] = None,
        location: str = "",
        found_on: str = "",
    ) -> SearchOutput:
        model = self._check_model(model)
        k = max(1, int(k))
        query_path = "<image>"
        if isinstance(image, (str, Path)):
            query_path = str(image)
            if true_item_id is None:
                true_item_id = self.item_id_for_path(image)
            pil = Image.open(image).convert("RGB")
        else:
            pil = image.convert("RGB")
        with self._lock:
            encoder = self._encoder(model)
            retriever = Retriever(encoder, self.indexes[model])
            result = retriever.retrieve_image(
                pil, k=self.indexes[model].gallery_size, query_path=query_path
            )
        hits: List[Hit] = []
        for rank, (item_id, rel, score, role, group) in enumerate(
            zip(
                result.ranked_item_ids,
                result.ranked_paths,
                result.scores,
                result.ranked_roles,
                result.ranked_hard_groups,
            ),
            start=1,
        ):
            rel_norm = str(rel).replace("\\", "/")
            meta = self.gallery_by_path.get(rel_norm, {})
            text = _clean_text(meta.get("text") or meta.get("category") or "")
            hits.append(
                Hit(
                    rank=rank,
                    score=score,
                    item_id=str(item_id),
                    rel_path=rel_norm,
                    abs_path=str(self._resolve(rel_norm)),
                    role=str(role or meta.get("role") or ""),
                    hard_group=str(group or meta.get("hard_group") or ""),
                    category=str(meta.get("category") or ""),
                    text=text,
                    location=_clean_location(meta.get("location")),
                    found_on=_clean_location(meta.get("date")),
                    matched=bool(true_item_id) and str(item_id) == str(true_item_id),
                )
            )
        hits, note = _narrow_hits(hits, location, found_on, k)
        return SearchOutput(
            model=model,
            gallery_size=result.gallery_size,
            hits=hits,
            true_item_id=true_item_id or None,
            narrowed=note,
        )

    def search_text(
        self,
        text: str,
        k: int = 5,
        location: str = "",
        found_on: str = "",
    ) -> SearchOutput:
        """Rank lost-item photos by a typed description.

        CLIP compares the phrase with every gallery photo. Photos whose
        labels share those words rank higher, and a color word such as
        "white" prefers labels that include that color.
        """
        query = " ".join(str(text or "").split())
        if not query:
            raise ValueError("Type a description, such as water bottle.")
        if "clip" not in self.indexes:
            raise ValueError("Text search needs the CLIP gallery index.")
        k = max(1, int(k))
        with self._lock:
            encoder = self._encoder("clip")
            query_vec = encoder.encode_text(query)
        index = self.indexes["clip"]
        scores = index.embeddings @ np.asarray(query_vec, dtype=np.float32)
        tokens = [tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if len(tok) > 2]
        best: Dict[str, tuple] = {}
        for i, clip_score in enumerate(scores.tolist()):
            rel = str(index.image_paths[i]).replace("\\", "/")
            meta = self.gallery_by_path.get(rel, {})
            bonus = _keyword_bonus(meta, index.hard_groups[i], tokens)
            total = float(clip_score) + bonus
            item_id = str(index.item_ids[i])
            prev = best.get(item_id)
            if prev is None or total > prev[0]:
                best[item_id] = (total, i, float(clip_score), bonus)
        ranked = sorted(best.values(), key=lambda row: row[0], reverse=True)
        hits: List[Hit] = []
        for rank, (total, i, clip_score, bonus) in enumerate(ranked, start=1):
            rel = str(index.image_paths[i]).replace("\\", "/")
            meta = self.gallery_by_path.get(rel, {})
            hits.append(
                Hit(
                    rank=rank,
                    score=total,
                    item_id=str(index.item_ids[i]),
                    rel_path=rel,
                    abs_path=str(self._resolve(rel)),
                    role=str(index.roles[i] or meta.get("role") or ""),
                    hard_group=str(index.hard_groups[i] or meta.get("hard_group") or ""),
                    category=str(meta.get("category") or ""),
                    text=_clean_text(meta.get("text") or meta.get("category") or ""),
                    location=_clean_location(meta.get("location")),
                    found_on=_clean_location(meta.get("date")),
                    matched=False,
                )
            )
        hits, note = _narrow_hits(hits, location, found_on, k)
        return SearchOutput(
            model="clip",
            gallery_size=index.gallery_size,
            hits=hits,
            query_text=query,
            narrowed=note,
        )

    def add_found_item(
        self,
        image: Union[Image.Image, str, Path],
        description: str,
        location: str = "",
        found_on: str = "",
    ) -> dict:
        """Save a found item into the live gallery so later searches can return it.

        The course manifest and its gallery indexes stay unchanged. This writes
        a separate submissions manifest and embedding file, then appends the
        new vector to the indexes already loaded for search.
        """
        description = " ".join(str(description or "").split())
        if len(description) < 2:
            raise ValueError("Describe the item in a few words, such as white water bottle.")
        if len(description) > 120:
            description = description[:120].rstrip()
        place = " ".join(str(location or "").split())[:80]
        when = _clean_location(found_on) or date.today().isoformat()
        if isinstance(image, Image.Image):
            pil = image.convert("RGB")
        else:
            pil = Image.open(image).convert("RGB")

        with self._lock:
            item_id = self._next_found_id()
            rel = f"data/gallery/submissions/{item_id}.jpg"
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            pil.save(dest, format="JPEG", quality=90)
            row = {key: "" for key in _SUBMISSION_FIELDS}
            row.update(
                {
                    "item_id": item_id,
                    "image_path": rel,
                    "split": "gallery",
                    "role": "found",
                    "text": description,
                    "category": description,
                    "location": place,
                    "date": when,
                    "source": "user_submission",
                    "notes": "added in the demo",
                }
            )
            vectors = {
                model: np.asarray(self._encoder(model).encode_pil([pil])[0], dtype=np.float32)
                for model in self.indexes
            }
            self._submission_rows.append(row)
            self.gallery_by_path[rel] = row
            self._write_submissions()
            for model, vec in vectors.items():
                self._append_submission_vector(model, vec, row)
            gallery_size = self.indexes[next(iter(self.indexes))].gallery_size
        return {
            "item_id": item_id,
            "rel_path": rel,
            "description": description,
            "location": place,
            "found_on": when,
            "gallery_size": gallery_size,
        }

    def encode_pending_submissions(self) -> int:
        """Embed any saved submissions that are not in the submission index yet."""
        encoded = 0
        with self._lock:
            for model, missing in list(self._pending_submissions.items()):
                still_missing: List[dict] = []
                for row in missing:
                    rel = str(row.get("image_path") or "").replace("\\", "/")
                    path = self.root / rel
                    if not path.is_file():
                        continue
                    vec = np.asarray(self._encoder(model).encode_one(path), dtype=np.float32)
                    self._append_submission_vector(model, vec, row)
                    encoded += 1
                self._pending_submissions[model] = still_missing
        return encoded

    def _load_submissions(self) -> None:
        rows = self._read_submissions()
        usable: List[dict] = []
        for row in rows:
            rel = str(row.get("image_path") or "").replace("\\", "/")
            if not rel or not (self.root / rel).is_file():
                continue
            row = dict(row)
            row["image_path"] = rel
            usable.append(row)
            self.gallery_by_path[rel] = row
        self._submission_rows = usable
        for model, index in self.indexes.items():
            stored = self._stored_submission_index(model, index.dim)
            by_path = {
                str(path).replace("\\", "/"): i for i, path in enumerate(stored.image_paths)
            }
            keep: List[int] = []
            missing: List[dict] = []
            for row in usable:
                rel = row["image_path"]
                if rel in by_path:
                    keep.append(by_path[rel])
                else:
                    missing.append(row)
            ready = stored.subset(keep) if keep else _empty_index(index.dim)
            self.submission_indexes[model] = ready
            self._pending_submissions[model] = missing
            index.extend(ready)

    def _stored_submission_index(self, model: str, dim: int) -> EmbeddingIndex:
        path = self._submission_embed_path(model)
        if not path.exists():
            return _empty_index(dim)
        loaded = EmbeddingIndex.load(path)
        if loaded.gallery_size and loaded.dim != dim:
            raise ValueError(
                f"{path.name} has dim {loaded.dim}, expected {dim}. "
                "Delete that file and add the item again."
            )
        return loaded

    def _append_submission_vector(self, model: str, vec: np.ndarray, row: dict) -> None:
        extra = EmbeddingIndex(
            embeddings=np.asarray(vec, dtype=np.float32).reshape(1, -1),
            item_ids=[str(row["item_id"])],
            image_paths=[str(row["image_path"])],
            roles=[str(row.get("role") or "found")],
            hard_groups=[str(row.get("hard_group") or "")],
        )
        if model not in self.submission_indexes:
            self.submission_indexes[model] = _empty_index(extra.dim)
        self.submission_indexes[model].extend(extra)
        self.indexes[model].extend(extra)
        self.submission_indexes[model].save(self._submission_embed_path(model))

    def _submission_embed_path(self, model: str) -> Path:
        return self.root / self.cfg["paths"]["embeddings_dir"] / f"submissions_{model}.npz"

    def _next_found_id(self) -> str:
        taken = {str(row.get("item_id") or "") for row in self._submission_rows}
        number = 1
        while True:
            item_id = f"found_{number:04d}"
            if item_id not in taken:
                return item_id
            number += 1

    def _read_submissions(self) -> List[dict]:
        if not self.submissions_csv.is_file():
            return []
        with self.submissions_csv.open(newline="", encoding="utf-8") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    def _write_submissions(self) -> None:
        self.submissions_csv.parent.mkdir(parents=True, exist_ok=True)
        with self.submissions_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_SUBMISSION_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in self._submission_rows:
                writer.writerow({key: row.get(key, "") for key in _SUBMISSION_FIELDS})

    def _check_model(self, model: str) -> str:
        key = (model or "").lower().strip()
        if key not in self.indexes:
            have = ", ".join(self.available_models()) or "none"
            raise ValueError(f"Unknown model '{model}'. Available indexes: {have}.")
        return key

    def _encoder(self, model: str):
        if model not in self._encoders:
            print(f"Loading {MODEL_LABELS.get(model, model)} on {self.device} …", flush=True)
            if model == "resnet50":
                self._encoders[model] = build_encoder(model, device=self.device, l2_normalize=True)
            else:
                clip_cfg = self.cfg.get("models", {}).get("clip", {})
                self._encoders[model] = build_encoder(
                    "clip",
                    device=self.device,
                    l2_normalize=True,
                    model_name=clip_cfg.get("name", "ViT-B-32"),
                    pretrained=clip_cfg.get("pretrained", "openai"),
                )
            print(f"Ready: {MODEL_LABELS.get(model, model)}", flush=True)
        return self._encoders[model]

    def _rel(self, path: Union[str, Path]) -> str:
        path = Path(path)
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return path.as_posix().replace("\\", "/")

    def _resolve(self, rel_or_abs: str) -> Path:
        path = Path(rel_or_abs)
        if path.is_file():
            return path
        return self.root / rel_or_abs


_COLOR_WORDS = {
    "white",
    "black",
    "blue",
    "red",
    "green",
    "pink",
    "brown",
    "beige",
    "gray",
    "grey",
    "silver",
    "gold",
    "yellow",
    "orange",
    "purple",
}


def _label_words(meta: dict, hard_group: str) -> set:
    hay = " ".join(
        [
            str(meta.get("category") or ""),
            str(meta.get("text") or ""),
            str(meta.get("location") or ""),
            str(meta.get("hard_group") or hard_group or ""),
        ]
    ).lower()
    return set(re.findall(r"[a-z0-9]+", hay))


def _keyword_bonus(meta: dict, hard_group: str, tokens: List[str]) -> float:
    """Lift the right kind of object, then prefer a stated color on that object.

    A scarf caption that merely says "white" should not outrank a bottle
    when the query is "white water bottle".
    """
    if not tokens:
        return 0.0
    words = _label_words(meta, hard_group)
    colors = [tok for tok in tokens if tok in _COLOR_WORDS]
    objects = [tok for tok in tokens if tok not in _COLOR_WORDS]
    matches_object = any(tok in words for tok in objects) if objects else False
    matches_color = any(color in words for color in colors) if colors else False
    bonus = 0.0
    if matches_object:
        bonus += 0.35
    elif not objects and matches_color:
        bonus += 0.2
    if matches_color and (matches_object or not objects):
        bonus += 0.25
    # A photo someone just added should show up for the words they typed,
    # ahead of older gallery photos that happen to use the same word.
    reported = str(meta.get("role") or "") == "found"
    query_matches = matches_object or (not objects and matches_color)
    if reported and query_matches and (not colors or matches_color):
        bonus += 0.15
    return bonus


def _empty_index(dim: int) -> EmbeddingIndex:
    return EmbeddingIndex(
        embeddings=np.zeros((0, dim), dtype=np.float32),
        item_ids=[],
        image_paths=[],
        roles=[],
        hard_groups=[],
    )


def _narrow_hits(
    hits: List[Hit],
    location: str,
    found_on: str,
    k: int,
) -> tuple:
    """Re-rank with place and date after the visual or text score.

    Empty fields leave the order unchanged. A filled field adds 0.20 when
    the stored place contains that text, or the stored date starts with it.
    """
    place = _clean_location(location)
    when = _clean_location(found_on)
    if hits and (place or when):
        ranked = apply_metadata_filter(
            [
                RankedHit(
                    item_id=hit.item_id,
                    path=hit.rel_path,
                    score=hit.score,
                    role=hit.role,
                    hard_group=hit.hard_group,
                    category=hit.category,
                    location=hit.location,
                    date=hit.found_on,
                )
                for hit in hits
            ],
            location=place or None,
            date_prefix=when or None,
            mode="boost",
            boost=0.20,
        )
        by_path = {hit.rel_path: hit for hit in hits}
        hits = []
        for row in ranked:
            hit = by_path[row.path]
            hit.score = float(row.score)
            hits.append(hit)
    hits = hits[: max(1, int(k))]
    for rank, hit in enumerate(hits, start=1):
        hit.rank = rank
    notes = []
    if place:
        notes.append(f"place **{place}**")
    if when:
        notes.append(f"date **{when}**")
    note = None
    if notes:
        note = "After the match, photos that share the " + " and ".join(notes) + " rank higher."
    return hits, note


def _clean_location(value: object) -> str:
    text = " ".join(str(value or "").split())
    if text.lower() in {"", "nan", "none"}:
        return ""
    return text


def _clean_text(text: object, limit: int = 90) -> str:
    raw = " ".join(str(text).split())
    if len(raw) > limit:
        return raw[: limit - 1].rstrip() + "…"
    return raw
