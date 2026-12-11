#!/usr/bin/env python3
"""Create a tiny synthetic mini-dataset for CPU smoke tests.

Produces colored placeholder images + manifest. Replace with real photos later.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# (item_id, role, hard_group, category, color RGB, n_gallery_views, has_query)
ITEMS = [
    # Labeled multi-view items
    ("bottle_red_01", "labeled", "", "bottle", (180, 40, 40), 2, True),
    ("bottle_blue_01", "labeled", "", "bottle", (40, 80, 180), 2, True),
    ("mug_white_01", "labeled", "", "mug", (230, 230, 230), 2, True),
    ("wallet_brown_01", "labeled", "", "wallet", (120, 70, 40), 2, True),
    # Hard groups (visually similar)
    ("bottle_black_01", "hard", "black_bottle", "bottle", (20, 20, 20), 2, True),
    ("bottle_black_02", "hard", "black_bottle", "bottle", (35, 35, 35), 2, True),
    ("bottle_black_03", "hard", "black_bottle", "bottle", (15, 15, 25), 2, True),
    ("keys_01", "hard", "keys", "keys", (160, 160, 80), 2, True),
    ("keys_02", "hard", "keys", "keys", (150, 155, 70), 2, True),
    ("keys_03", "hard", "keys", "keys", (170, 165, 90), 2, True),
    ("earbuds_01", "hard", "earbuds_case", "earbuds", (50, 50, 55), 2, True),
    ("earbuds_02", "hard", "earbuds_case", "earbuds", (60, 55, 50), 2, True),
    ("backpack_01", "hard", "backpack", "backpack", (30, 50, 90), 2, True),
    ("backpack_02", "hard", "backpack", "backpack", (35, 45, 100), 2, True),
    # Distractors (gallery only)
    ("dist_umbrella_01", "distractor", "", "umbrella", (90, 20, 120), 1, False),
    ("dist_hat_01", "distractor", "", "hat", (200, 100, 50), 1, False),
    ("dist_phone_01", "distractor", "", "phone", (10, 10, 10), 1, False),
    ("dist_laptop_01", "distractor", "", "laptop", (80, 80, 90), 1, False),
    ("dist_scarf_01", "distractor", "", "scarf", (180, 40, 100), 1, False),
    ("dist_charger_01", "distractor", "", "charger", (40, 40, 40), 1, False),
]


def draw_item(color, label: str, size=(224, 224), noise: int = 0) -> Image.Image:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    # Simple shape so same-item views share structure
    margin = 40 + noise
    draw.rectangle([margin, margin, size[0] - margin, size[1] - margin], outline=(255, 255, 255), width=3)
    draw.ellipse([70 + noise, 70, 154 + noise, 154], outline=(200, 200, 200), width=2)
    draw.text((16, 16), label[:18], fill=(255, 255, 255))
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic mini dataset")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root",
    )
    args = parser.parse_args()
    root: Path = args.root
    gallery_dir = root / "data" / "gallery"
    query_dir = root / "data" / "queries"
    manifest_path = root / "data" / "manifests" / "mini_manifest.csv"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for item_id, role, hard_group, category, color, n_views, has_query in ITEMS:
        for v in range(n_views):
            fname = f"{item_id}_g{v}.png"
            rel = f"data/gallery/{fname}"
            draw_item(color, f"{item_id} g{v}", noise=v * 4).save(gallery_dir / fname)
            rows.append(
                {
                    "item_id": item_id,
                    "image_path": rel,
                    "split": "gallery",
                    "role": role,
                    "hard_group": hard_group,
                    "text": f"synthetic {category} {item_id}",
                    "category": category,
                    "location": "",
                    "date": "",
                    "source": "synthetic",
                    "notes": "placeholder for smoke test",
                }
            )
        if has_query:
            fname = f"{item_id}_q.png"
            rel = f"data/queries/{fname}"
            # Slight view shift for query
            draw_item(color, f"{item_id} q", noise=8).save(query_dir / fname)
            # Put half in val, half in test by hash
            split = "val" if hash(item_id) % 2 == 0 else "test"
            rows.append(
                {
                    "item_id": item_id,
                    "image_path": rel,
                    "split": split,
                    "role": role if role != "distractor" else "labeled",
                    "hard_group": hard_group,
                    "text": f"found {category}",
                    "category": category,
                    "location": "",
                    "date": "",
                    "source": "synthetic",
                    "notes": "query placeholder",
                }
            )

    fieldnames = [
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
        "notes",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_gal = sum(1 for r in rows if r["split"] == "gallery")
    n_q = sum(1 for r in rows if r["split"] in {"val", "test"})
    print(f"Wrote {len(rows)} rows → {manifest_path}")
    print(f"Gallery images: {n_gal} | Query images: {n_q}")
    print("Replace with real photos when ready; keep the same manifest schema.")


if __name__ == "__main__":
    main()
