# Data collection guide

A **public web batch** (Wikimedia Commons) lives under `data/gallery/web/` and `data/queries/web/` — see `DATA_SOURCES.md`. Anan's own phone photos live under `data/gallery/own/`, `data/queries/own/`, and `data/manifests/own_manifest.csv` (9 items, 13 found photos, added 8 Dec 2026). `scripts/build_combined_manifest.py` merges both into `data/manifests/manifest.csv`. A tiny **synthetic mini-dataset** still exists for quick CPU smoke tests. The web queries are still crops of the same source photo.

## Target dataset (from plan)

| Role | Goal |
| --- | --- |
| Labeled items | ~50 everyday items × 2–4 photos each (angles / lighting) |
| Distractors | Scraped campus L&F posts → expand gallery to **N ≈ 200–300** |
| Hard groups | Multiple visually similar distinct items: **black bottles, keys, earbuds cases, backpacks** |

## Folder layout

```
data/
  raw/           # originals as collected (do not overwrite)
  processed/     # resized / normalized copies used by pipeline
  gallery/       # images indexed as “lost” reports (+ distractors)
  queries/       # held-out “found” query images
  manifests/     # CSV/JSONL with schema below
```

## Manifest schema

See `manifests/SCHEMA.md`. Required columns:

`item_id`, `image_path`, `split`, `role`, `hard_group`

Optional: `text`, `category`, `location`, `date`, `source`, `notes`

- **role:** `labeled` | `distractor` | `hard`
- **split:** `gallery` | `val` | `test` (item-level holdout preferred)
- **hard_group:** e.g. `black_bottle`, `keys`, `earbuds_case`, `backpack`, or empty

## Collection steps

1. Photograph ~50 items × 2–4 views; vary angle, lighting, background.
2. For hard groups, collect ≥3 distinct but similar items per category.
3. Save distractors from public campus L&F posts: **images + public captions only**, course-private; strip PII / contacts; note source.
4. Fill the manifest; never put the same photo file in both query and gallery without documenting it.
5. Freeze gallery size **N** used for each reported experiment; always log N with Top-k / MRR.

## Privacy

Scraped social content stays course-private. Do not redistribute private contacts in the report or public repos.
