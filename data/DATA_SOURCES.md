# Data sources (course-private)

Public web images collected for CS441 Campus Lost-and-Found. **Images + short public captions + source URLs only.** No private contacts. Not for redistribution beyond the course.

## Policy

- Allowed: Wikimedia Commons, Openverse (CC0 / CC BY / CC BY-SA / PDM), other clearly public CC photos.
- **Not used:** Facebook / login-walled groups; Reddit skipped for this batch.
- Faces are incidental object photos only; no identity labels, phone numbers, or emails kept.

## How collected

```powershell
python scripts/scrape_public_images.py --target 220
python scripts/scrape_public_images.py --target 300 --resume
python scripts/supplement_earbuds.py   # optional hard-group top-up
python scripts/build_combined_manifest.py
```

**Openverse:** API returned 401 without a registered key in this environment; this batch is **Wikimedia Commons only**. Openverse can be re-enabled later with a public API key if desired.

- Raw downloads: `data/raw/web/`
- Gallery copies: `data/gallery/web/`
- Query copies: `data/queries/web/`
- Manifest: `data/manifests/web_manifest.csv`
- Resume state: `data/raw/web/scrape_state.json`

## Counts (this web batch)

These counts are the Wikimedia batch only. Own phone photos are merged later by `scripts/build_combined_manifest.py` (combined gallery **N = 241**, **178** queries).

- Manifest rows: **397**
- Gallery images: **232**
- Query images: **165**

### By provider

- `wikimedia_commons`: 397

### By license (as reported by API)

- `CC BY-SA 4.0`: 163
- `CC0`: 48
- `Public domain`: 45
- `CC BY 4.0`: 44
- `CC BY-SA 3.0`: 33
- `CC BY 2.0`: 25
- `CC BY-SA 2.0`: 19
- `No restrictions`: 14
- `FAL`: 3
- `CC BY-SA 3.0 fr`: 2
- `Copyrighted free use`: 1

## Multi-view note

True multi-angle photos of the same physical object are rare in CC search results. For labeled/hard items, a second **documented center-crop view** of the same public photo is used as the held-out query so match pairs exist until Anan adds real multi-view photos.

**Eval caveat:** Top-k on this crop-based query set is near-ceiling (same source photo) and is only a pipeline smoke check — not a claim about real lost/found difficulty.

## Per-image provenance

See `source_url` and `license` columns in `data/manifests/web_manifest.csv`.
