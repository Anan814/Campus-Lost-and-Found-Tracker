#!/usr/bin/env python3
"""Download license-friendly public item photos (Wikimedia Commons + Openverse).

Rules: no Facebook; Reddit skipped; store images + public captions + source URLs only.
Resume-safe via data/raw/web/scrape_state.json.

Examples:
  python scripts/scrape_public_images.py --target 220
  python scripts/scrape_public_images.py --target 100 --resume
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "web"
GALLERY_DIR = ROOT / "data" / "gallery" / "web"
QUERY_DIR = ROOT / "data" / "queries" / "web"
MANIFEST_PATH = ROOT / "data" / "manifests" / "web_manifest.csv"
STATE_PATH = RAW_DIR / "scrape_state.json"
SOURCES_MD = ROOT / "data" / "DATA_SOURCES.md"

USER_AGENT = (
    "CampusLostAndFoundCS441/0.1 "
    "(course project; educational; contact: course-private)"
)
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})

# Search plans: (query, role, hard_group, category, want_multiview)
# hard → visually similar clusters; labeled → multi-view match pairs; distractor → gallery filler
SEARCH_PLAN: List[Dict[str, Any]] = [
    # Hard groups
    {"query": "black water bottle", "role": "hard", "hard_group": "black_bottle", "category": "bottle", "n": 24, "multiview": True},
    {"query": "black reusable bottle", "role": "hard", "hard_group": "black_bottle", "category": "bottle", "n": 12, "multiview": True},
    {"query": "set of keys", "role": "hard", "hard_group": "keys", "category": "keys", "n": 20, "multiview": True},
    {"query": "house keys keyring", "role": "hard", "hard_group": "keys", "category": "keys", "n": 12, "multiview": True},
    {"query": "wireless earbuds case", "role": "hard", "hard_group": "earbuds_case", "category": "earbuds", "n": 18, "multiview": True},
    {"query": "earbud charging case", "role": "hard", "hard_group": "earbuds_case", "category": "earbuds", "n": 10, "multiview": True},
    {"query": "backpack", "role": "hard", "hard_group": "backpack", "category": "backpack", "n": 22, "multiview": True},
    {"query": "school backpack bag", "role": "hard", "hard_group": "backpack", "category": "backpack", "n": 12, "multiview": True},
    # Labeled everyday (multi-view when possible)
    {"query": "coffee mug", "role": "labeled", "hard_group": "", "category": "mug", "n": 12, "multiview": True},
    {"query": "leather wallet", "role": "labeled", "hard_group": "", "category": "wallet", "n": 10, "multiview": True},
    {"query": "umbrella", "role": "labeled", "hard_group": "", "category": "umbrella", "n": 8, "multiview": True},
    {"query": "wristwatch", "role": "labeled", "hard_group": "", "category": "watch", "n": 8, "multiview": True},
    {"query": "sunglasses", "role": "labeled", "hard_group": "", "category": "sunglasses", "n": 8, "multiview": True},
    {"query": "water bottle blue", "role": "labeled", "hard_group": "", "category": "bottle", "n": 8, "multiview": True},
    # Distractors (single gallery images)
    {"query": "laptop computer", "role": "distractor", "hard_group": "", "category": "laptop", "n": 14, "multiview": False},
    {"query": "smartphone", "role": "distractor", "hard_group": "", "category": "phone", "n": 12, "multiview": False},
    {"query": "baseball cap hat", "role": "distractor", "hard_group": "", "category": "hat", "n": 10, "multiview": False},
    {"query": "scarf", "role": "distractor", "hard_group": "", "category": "scarf", "n": 8, "multiview": False},
    {"query": "power adapter charger", "role": "distractor", "hard_group": "", "category": "charger", "n": 8, "multiview": False},
    {"query": "notebook journal", "role": "distractor", "hard_group": "", "category": "notebook", "n": 8, "multiview": False},
    {"query": "glove", "role": "distractor", "hard_group": "", "category": "glove", "n": 8, "multiview": False},
    {"query": "bicycle helmet", "role": "distractor", "hard_group": "", "category": "helmet", "n": 8, "multiview": False},
    {"query": "thermos flask", "role": "distractor", "hard_group": "", "category": "thermos", "n": 8, "multiview": False},
    {"query": "headphones", "role": "distractor", "hard_group": "", "category": "headphones", "n": 8, "multiview": False},
    {"query": "camera", "role": "distractor", "hard_group": "", "category": "camera", "n": 8, "multiview": False},
    {"query": "USB flash drive", "role": "distractor", "hard_group": "", "category": "usb", "n": 6, "multiview": False},
]

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def load_state() -> Dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"downloaded_urls": [], "item_ids": [], "rows": []}


def save_state(state: Dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:n] or "item").rstrip("_")


def short_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]


def clean_caption(text: Optional[str], limit: int = 180) -> str:
    if not text:
        return ""
    t = re.sub(r"<[^>]+>", " ", text)
    t = re.sub(r"\s+", " ", t).strip()
    # Drop emails / phones if present
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[redacted]", t)
    t = re.sub(r"\+?\d[\d\s().-]{7,}\d", "[redacted]", t)
    return t[:limit]


def fetch_wikimedia(query: str, limit: int = 30) -> List[Dict[str, str]]:
    """Search Commons file namespace; return {url, page_url, title, caption, license, source}."""
    api = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,  # File:
        "gsrlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime|size",
        "iiurlwidth": 800,
    }
    try:
        r = SESSION.get(api, params=params, timeout=45)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"  Wikimedia error for '{query}': {e}")
        return []

    out: List[Dict[str, str]] = []
    pages = (data.get("query") or {}).get("pages") or {}
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if not mime.startswith("image/"):
            continue
        if mime in {"image/svg+xml", "image/gif"}:
            continue
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        meta = info.get("extmetadata") or {}
        caption = (
            (meta.get("ImageDescription") or {}).get("value")
            or (meta.get("ObjectName") or {}).get("value")
            or page.get("title", "")
        )
        license_name = (meta.get("LicenseShortName") or {}).get("value") or "unknown"
        title = page.get("title", "").replace("File:", "")
        page_url = f"https://commons.wikimedia.org/wiki/File:{quote(title.replace(' ', '_'))}"
        out.append(
            {
                "url": url,
                "page_url": page_url,
                "title": title,
                "caption": clean_caption(caption),
                "license": license_name,
                "provider": "wikimedia_commons",
            }
        )
    return out


def fetch_openverse(query: str, limit: int = 30) -> List[Dict[str, str]]:
    """Openverse CC search (CC0 / BY / BY-SA)."""
    api = "https://api.openverse.org/v1/images/"
    params = {
        "q": query,
        "page_size": min(limit, 40),
        "license": "cc0,by,by-sa,pdm",
        "mature": "false",
    }
    try:
        r = SESSION.get(api, params=params, timeout=45)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"  Openverse error for '{query}': {e}")
        return []

    out: List[Dict[str, str]] = []
    for hit in data.get("results") or []:
        url = hit.get("url") or hit.get("thumbnail")
        if not url:
            continue
        out.append(
            {
                "url": url,
                "page_url": hit.get("foreign_landing_url") or hit.get("detail_url") or url,
                "title": hit.get("title") or query,
                "caption": clean_caption(hit.get("title") or ""),
                "license": hit.get("license") or "cc",
                "provider": f"openverse:{hit.get('provider') or 'unknown'}",
            }
        )
    return out


def download_image(url: str, dest: Path, retries: int = 4) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=60, stream=True)
            if r.status_code == 429:
                wait = 8 * (attempt + 1)
                print(f"    429 rate-limit; sleep {wait}s")
                time.sleep(wait)
                last_err = RuntimeError("429 Too many requests")
                continue
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(8192):
                    if chunk:
                        f.write(chunk)
            with Image.open(dest) as im:
                im.verify()
            with Image.open(dest) as im:
                im = im.convert("RGB")
                w, h = im.size
                scale = min(1.0, 1024 / max(w, h))
                if scale < 1.0:
                    im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                out = dest.with_suffix(".jpg")
                im.save(out, format="JPEG", quality=90)
                if out != dest and dest.exists():
                    dest.unlink()
            return True
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    print(f"    download failed: {last_err}")
    if dest.exists():
        dest.unlink(missing_ok=True)
    return False


def make_alt_view(src_jpg: Path, dest_jpg: Path) -> bool:
    """Second view from same public photo (documented crop) for labeled/hard pairs."""
    try:
        with Image.open(src_jpg) as im:
            im = im.convert("RGB")
            w, h = im.size
            # Slight center-crop + mild brightness shift via point
            left = int(w * 0.08)
            top = int(h * 0.06)
            right = int(w * 0.94)
            bottom = int(h * 0.96)
            crop = im.crop((left, top, right, bottom)).resize((w, h), Image.Resampling.LANCZOS)
            dest_jpg.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dest_jpg, format="JPEG", quality=90)
        return True
    except Exception as e:
        print(f"    alt view failed: {e}")
        return False


def gallery_count_from_rows(rows: List[Dict[str, str]]) -> int:
    return sum(1 for r in rows if r.get("split") == "gallery")


def write_manifest(rows: List[Dict[str, str]]) -> None:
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
        "source_url",
        "license",
        "notes",
    ]
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def write_sources_md(rows: List[Dict[str, str]]) -> None:
    providers: Dict[str, int] = {}
    licenses: Dict[str, int] = {}
    for r in rows:
        providers[r.get("source", "?")] = providers.get(r.get("source", "?"), 0) + 1
        licenses[r.get("license", "?")] = licenses.get(r.get("license", "?"), 0) + 1

    n_gal = gallery_count_from_rows(rows)
    n_q = sum(1 for r in rows if r.get("split") in {"val", "test"})
    lines = [
        "# Data sources (course-private)",
        "",
        "Public web images collected for CS441 Campus Lost-and-Found. "
        "**Images + short public captions + source URLs only.** "
        "No private contacts. Not for redistribution beyond the course.",
        "",
        "## Policy",
        "",
        "- Allowed: Wikimedia Commons, Openverse (CC0 / CC BY / CC BY-SA / PDM), other clearly public CC photos.",
        "- **Not used:** Facebook / login-walled groups; Reddit skipped for this batch.",
        "- Faces are incidental object photos only; no identity labels, phone numbers, or emails kept.",
        "",
        "## How collected",
        "",
        "```powershell",
        "python scripts/scrape_public_images.py --target 220",
        "python scripts/scrape_public_images.py --target 220 --resume",
        "```",
        "",
        f"- Raw downloads: `data/raw/web/`",
        f"- Gallery copies: `data/gallery/web/`",
        f"- Query copies: `data/queries/web/`",
        f"- Manifest: `data/manifests/web_manifest.csv`",
        f"- Resume state: `data/raw/web/scrape_state.json`",
        "",
        "## Counts (this batch)",
        "",
        f"- Manifest rows: **{len(rows)}**",
        f"- Gallery images: **{n_gal}**",
        f"- Query images: **{n_q}**",
        "",
        "### By provider",
        "",
    ]
    for k, v in sorted(providers.items(), key=lambda x: -x[1]):
        lines.append(f"- `{k}`: {v}")
    lines += ["", "### By license (as reported by API)", ""]
    for k, v in sorted(licenses.items(), key=lambda x: -x[1]):
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "## Multi-view note",
        "",
        "True multi-angle photos of the same physical object are rare in CC search results. "
        "For labeled/hard items, a second **documented center-crop view** of the same public "
        "photo is used as the held-out query so match pairs exist until Anan adds real multi-view photos.",
        "",
        "## Per-image provenance",
        "",
        "See `source_url` and `license` columns in `data/manifests/web_manifest.csv`.",
        "",
    ]
    SOURCES_MD.write_text("\n".join(lines), encoding="utf-8")


def collect_candidates(query: str, need: int) -> List[Dict[str, str]]:
    hits: List[Dict[str, str]] = []
    seen = set()
    for fetcher in (fetch_wikimedia, fetch_openverse):
        for h in fetcher(query, limit=max(need * 2, 20)):
            u = h["url"]
            if u in seen:
                continue
            seen.add(u)
            hits.append(h)
        time.sleep(0.4)
        if len(hits) >= need * 2:
            break
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape public CC item photos")
    parser.add_argument("--target", type=int, default=220, help="Target gallery image count")
    parser.add_argument("--resume", action="store_true", help="Continue from scrape_state.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    QUERY_DIR.mkdir(parents=True, exist_ok=True)

    state = load_state() if args.resume else {"downloaded_urls": [], "item_ids": [], "rows": []}
    downloaded = set(state.get("downloaded_urls") or [])
    rows: List[Dict[str, str]] = list(state.get("rows") or [])
    # Keep only rows whose files still exist
    rows = [r for r in rows if (ROOT / r["image_path"]).exists()]

    print(f"Start gallery={gallery_count_from_rows(rows)} target={args.target}")

    for plan in SEARCH_PLAN:
        if gallery_count_from_rows(rows) >= args.target:
            break
        query = plan["query"]
        role = plan["role"]
        hard_group = plan["hard_group"]
        category = plan["category"]
        want = int(plan["n"])
        multiview = bool(plan["multiview"])
        print(f"\n[{role}/{hard_group or '-'}] {query} (want ~{want})")

        candidates = collect_candidates(query, need=want)
        random.shuffle(candidates)
        got = 0
        for hit in candidates:
            if got >= want or gallery_count_from_rows(rows) >= args.target:
                break
            url = hit["url"]
            if url in downloaded:
                continue
            sid = short_id(url)
            item_id = f"web_{slug(category)}_{slug(hard_group or role)}_{sid}"
            raw_name = f"{item_id}_src"
            raw_path = RAW_DIR / category / f"{raw_name}.bin"
            if not download_image(url, raw_path):
                continue
            jpg = (RAW_DIR / category / f"{raw_name}.jpg")
            if not jpg.exists():
                # download_image may have renamed
                matches = list((RAW_DIR / category).glob(f"{raw_name}.*"))
                if not matches:
                    continue
                jpg = matches[0]

            gal_name = f"{item_id}_g0.jpg"
            gal_rel = f"data/gallery/web/{gal_name}"
            gal_path = ROOT / gal_rel
            gal_path.parent.mkdir(parents=True, exist_ok=True)
            Image.open(jpg).convert("RGB").save(gal_path, quality=90)

            notes = "public web image; course-private"
            if multiview:
                notes += "; query is documented crop of same source photo"

            rows.append(
                {
                    "item_id": item_id,
                    "image_path": gal_rel.replace("\\", "/"),
                    "split": "gallery",
                    "role": role,
                    "hard_group": hard_group,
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

            if multiview:
                q_name = f"{item_id}_q.jpg"
                q_rel = f"data/queries/web/{q_name}"
                q_path = ROOT / q_rel
                if make_alt_view(gal_path, q_path):
                    q_split = "val" if int(sid[:2], 16) % 2 == 0 else "test"
                    rows.append(
                        {
                            "item_id": item_id,
                            "image_path": q_rel.replace("\\", "/"),
                            "split": q_split,
                            "role": role,
                            "hard_group": hard_group,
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
            got += 1
            state = {
                "downloaded_urls": sorted(downloaded),
                "item_ids": sorted({r["item_id"] for r in rows}),
                "rows": rows,
            }
            if got % 5 == 0:
                save_state(state)
                write_manifest(rows)
            print(f"  + {item_id}  gallery_N={gallery_count_from_rows(rows)}")
            time.sleep(0.25)

    save_state({"downloaded_urls": sorted(downloaded), "item_ids": sorted({r['item_id'] for r in rows}), "rows": rows})
    write_manifest(rows)
    write_sources_md(rows)

    # Summary
    from collections import Counter

    roles = Counter(r["role"] for r in rows if r["split"] == "gallery")
    hgs = Counter(r["hard_group"] for r in rows if r["split"] == "gallery" and r.get("hard_group"))
    print("\n=== DONE ===")
    print(f"Gallery N={gallery_count_from_rows(rows)}  queries={sum(1 for r in rows if r['split'] in {'val','test'})}")
    print(f"Roles (gallery): {dict(roles)}")
    print(f"Hard groups (gallery): {dict(hgs)}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Sources: {SOURCES_MD}")


if __name__ == "__main__":
    main()
