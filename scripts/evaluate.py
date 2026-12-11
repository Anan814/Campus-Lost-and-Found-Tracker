#!/usr/bin/env python3
"""Evaluate Top-k / MRR; always log gallery size N; optional Top-k vs N curve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.encoders import build_encoder
from src.index import EmbeddingIndex
from src.metrics import evaluate_retrieval, evaluate_vs_n
from src.retrieve import Retriever
from src.splits import load_manifest, query_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval metrics")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--model", choices=["resnet50", "clip"], default="resnet50")
    parser.add_argument("--index", type=Path, default=None, help="Precomputed .npz index")
    parser.add_argument("--split", choices=["val", "test", "both"], default="val")
    parser.add_argument("--curve", action="store_true", help="Also report Top-k vs N curve")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device or cfg.get("device", "cpu")
    k_list = list(cfg.get("retrieval", {}).get("k", [1, 3, 5, 10]))
    manifest_path = ROOT / cfg["paths"]["manifest"]
    index_path = args.index or (ROOT / cfg["paths"]["embeddings_dir"] / f"gallery_{args.model}.npz")

    if not index_path.exists():
        raise SystemExit(f"Missing index {index_path}. Run scripts/embed_gallery.py --model {args.model} first.")

    index = EmbeddingIndex.load(index_path)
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
    retriever = Retriever(enc, index)

    df = load_manifest(manifest_path)
    splits = ["val", "test"] if args.split == "both" else [args.split]
    qdf = query_frame(df, splits=splits)
    if qdf.empty:
        raise SystemExit(f"No queries for splits={splits}")

    # Full ranking over gallery for curve support
    ranked_ids = []
    true_ids = []
    for _, row in qdf.iterrows():
        qpath = ROOT / row["image_path"]
        # Exclude identical path if somehow present
        result = retriever.retrieve(qpath, k=index.gallery_size)
        # Filter out the query file itself if it leaked into gallery
        filtered = [
            (iid, p)
            for iid, p in zip(result.ranked_item_ids, result.ranked_paths)
            if p.replace("\\", "/") != row["image_path"].replace("\\", "/")
        ]
        ranked_ids.append([iid for iid, _ in filtered] if filtered else result.ranked_item_ids)
        true_ids.append(str(row["item_id"]))

    N = index.gallery_size
    metrics = evaluate_retrieval(ranked_ids, true_ids, k_list=k_list, gallery_size=N)
    print(json.dumps(metrics, indent=2))

    out_dir = ROOT / cfg["paths"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{args.model}_{args.split}.json"
    payload = {"model": args.model, "split": args.split, "metrics": metrics}

    if args.curve:
        n_curve = list(cfg.get("gallery", {}).get("n_curve", [50, 100, 200, 300]))
        # Cap at available ranking length
        max_len = max(len(r) for r in ranked_ids) if ranked_ids else 0
        n_curve = [n for n in n_curve if n <= max_len] or [max_len]
        curve = evaluate_vs_n(ranked_ids, true_ids, n_values=n_curve, k_list=k_list, full_gallery_size=N)
        payload["vs_n_curve"] = curve
        print("\nTop-k vs N curve:")
        for row in curve:
            top3 = row["top_k"].get(3, {}).get("value")
            print(f"  N={row['gallery_size']}: Top-3={top3:.3f}  MRR={row['mrr']['value']:.3f}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
