#!/usr/bin/env python3
"""CPU smoke test: synthetic data → ResNet embed → retrieve → metrics.

CLIP is optional (--clip) because first download is heavier.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end smoke test on CPU")
    parser.add_argument("--clip", action="store_true", help="Also run CLIP ViT-B/32 path")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    py = sys.executable
    run([py, str(ROOT / "scripts" / "create_synthetic_mini.py"), "--root", str(ROOT)])
    run(
        [
            py,
            str(ROOT / "scripts" / "embed_gallery.py"),
            "--model",
            "resnet50",
            "--device",
            args.device,
        ]
    )
    run(
        [
            py,
            str(ROOT / "scripts" / "evaluate.py"),
            "--model",
            "resnet50",
            "--split",
            "val",
            "--curve",
            "--device",
            args.device,
        ]
    )

    # Quick single-query retrieve sanity check
    from src.encoders import build_encoder
    from src.index import EmbeddingIndex
    from src.retrieve import Retriever
    from src.splits import load_manifest, query_frame

    index = EmbeddingIndex.load(ROOT / "artifacts" / "embeddings" / "gallery_resnet50.npz")
    enc = build_encoder("resnet50", device=args.device, l2_normalize=True)
    retriever = Retriever(enc, index)
    qdf = query_frame(load_manifest(ROOT / "data" / "manifests" / "mini_manifest.csv"), splits=["val"])
    row = qdf.iloc[0]
    result = retriever.retrieve(ROOT / row["image_path"], k=3)
    print("\nSample retrieve:")
    print(json.dumps(result.to_dict(), indent=2))
    assert result.gallery_size == index.gallery_size
    print(f"OK ResNet smoke test (N={result.gallery_size})")

    if args.clip:
        run(
            [
                py,
                str(ROOT / "scripts" / "embed_gallery.py"),
                "--model",
                "clip",
                "--device",
                args.device,
            ]
        )
        run(
            [
                py,
                str(ROOT / "scripts" / "evaluate.py"),
                "--model",
                "clip",
                "--split",
                "val",
                "--device",
                args.device,
            ]
        )
        print("OK CLIP smoke test")

    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
