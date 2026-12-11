#!/usr/bin/env python3
"""Extra Wikimedia pulls for earbuds_case hard group."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.scrape_public_images import (  # noqa: E402
    RAW_DIR,
    collect_candidates,
    download_image,
    gallery_count_from_rows,
    load_state,
    make_alt_view,
    save_state,
    short_id,
    write_manifest,
    write_sources_md,
)


def main() -> None:
    state = load_state()
    downloaded = set(state.get("downloaded_urls") or [])
    rows = [r for r in (state.get("rows") or []) if (ROOT / r["image_path"]).exists()]
    queries = [
        "AirPods case",
        "earbuds charging case",
        "in-ear headphones case",
        "bluetooth earphone case",
        "wireless earphones box",
    ]
    added = 0
    for q in queries:
        if added >= 12:
            break
        hits = collect_candidates(q, need=20)
        for hit in hits:
            if added >= 12:
                break
            url = hit["url"]
            if url in downloaded:
                continue
            sid = short_id(url)
            item_id = f"web_earbuds_earbuds_case_{sid}"
            category = "earbuds"
            raw_path = RAW_DIR / category / f"{item_id}_src.bin"
            if not download_image(url, raw_path):
                continue
            jpg = RAW_DIR / category / f"{item_id}_src.jpg"
            if not jpg.exists():
                continue
            gal_rel = f"data/gallery/web/{item_id}_g0.jpg"
            Image.open(jpg).convert("RGB").save(ROOT / gal_rel, quality=90)
            notes = (
                "public web image; course-private; "
                "query is documented crop of same source photo"
            )
            rows.append(
                {
                    "item_id": item_id,
                    "image_path": gal_rel,
                    "split": "gallery",
                    "role": "hard",
                    "hard_group": "earbuds_case",
                    "text": hit.get("caption") or hit.get("title") or category,
                    "category": category,
                    "location": "",
                    "date": "",
                    "source": hit.get("provider", "web"),
                    "source_url": hit.get("page_url") or url,
                    "license": hit.get("license", ""),
                    "notes": notes,
                }
            )
            q_rel = f"data/queries/web/{item_id}_q.jpg"
            if make_alt_view(ROOT / gal_rel, ROOT / q_rel):
                rows.append(
                    {
                        "item_id": item_id,
                        "image_path": q_rel,
                        "split": "val" if int(sid[:2], 16) % 2 == 0 else "test",
                        "role": "hard",
                        "hard_group": "earbuds_case",
                        "text": f"found {category}",
                        "category": category,
                        "location": "",
                        "date": "",
                        "source": hit.get("provider", "web"),
                        "source_url": hit.get("page_url") or url,
                        "license": hit.get("license", ""),
                        "notes": notes,
                    }
                )
            downloaded.add(url)
            added += 1
            print("+", item_id, "N=", gallery_count_from_rows(rows))
            time.sleep(0.6)

    state = {
        "downloaded_urls": sorted(downloaded),
        "item_ids": sorted({r["item_id"] for r in rows}),
        "rows": rows,
    }
    save_state(state)
    write_manifest(rows)
    write_sources_md(rows)
    print("earbuds added", added, "gallery", gallery_count_from_rows(rows))


if __name__ == "__main__":
    main()
