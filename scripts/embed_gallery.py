#!/usr/bin/env python3
"""Embed gallery images with ResNet-50 or CLIP ViT-B/32 and save index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.encoders import build_encoder
from src.retrieve import Retriever
from src.splits import load_manifest, gallery_frame
from src.index import EmbeddingIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed gallery and save index")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--model",
        choices=["resnet50", "clip"],
        default="resnet50",
        help="Encoder to use",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device or cfg.get("device", "cpu")
    batch_size = args.batch_size or int(cfg.get("batch_size", 8))
    manifest_path = args.manifest or (ROOT / cfg["paths"]["manifest"])
    out_dir = ROOT / cfg["paths"]["embeddings_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_manifest(manifest_path)
    gal = gallery_frame(df)
    print(f"Embedding {len(gal)} gallery rows with {args.model} on {device} …")

    if args.model == "resnet50":
        enc = build_encoder("resnet50", device=device, l2_normalize=True)
    else:
        clip_cfg = cfg.get("models", {}).get("clip", {})
        enc = build_encoder(
            "clip",
            device=device,
            l2_normalize=True,
            model_name=clip_cfg.get("name", "ViT-B-32"),
            pretrained=clip_cfg.get("pretrained", "openai"),
        )

    # Empty index placeholder then build
    index = EmbeddingIndex(
        embeddings=__import__("numpy").zeros((0, 1), dtype="float32"),
        item_ids=[],
        image_paths=[],
    )
    retriever = Retriever(enc, index)
    index = retriever.build_index_from_manifest(df, root=ROOT, batch_size=batch_size)

    out_path = out_dir / f"gallery_{args.model}.npz"
    index.save(out_path)
    print(f"Saved index N={index.gallery_size} dim={index.dim} → {out_path}")


if __name__ == "__main__":
    main()
