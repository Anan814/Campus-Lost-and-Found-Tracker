#!/usr/bin/env python3
"""Merge web, own-photo, and optional synthetic manifests into manifest.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--include-synthetic", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "manifests" / "manifest.csv",
    )
    args = p.parse_args()

    frames = []
    web = ROOT / "data" / "manifests" / "web_manifest.csv"
    if web.exists():
        frames.append(pd.read_csv(web))
    own = ROOT / "data" / "manifests" / "own_manifest.csv"
    if own.exists():
        frames.append(pd.read_csv(own))
    if args.include_synthetic:
        mini = ROOT / "data" / "manifests" / "mini_manifest.csv"
        if mini.exists():
            df = pd.read_csv(mini)
            if "source_url" not in df.columns:
                df["source_url"] = ""
            if "license" not in df.columns:
                df["license"] = "synthetic"
            frames.append(df)
    if not frames:
        raise SystemExit("No manifests to merge")
    out = pd.concat(frames, ignore_index=True)
    # Drop duplicate image_path
    out = out.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    n_gal = int((out["split"] == "gallery").sum())
    print(f"Wrote {len(out)} rows (gallery N={n_gal}) → {args.out}")


if __name__ == "__main__":
    main()
