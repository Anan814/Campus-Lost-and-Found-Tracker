# CS441 Project Report — Campus Lost-and-Found Tracker (draft)

**Author:** Anan Rahman (`arahm21`)  
**Course:** CS 441 Applied Machine Learning (FA2026)  
**Status:** Draft for the 13 Dec 2026 write-up. Combined metrics are still inflated by crop queries. Section 5.2 is the real-photo result.  
**Local code:** `C:\Users\Administrator\Documents\Artifical_Intelligence\Campus_Lost_and_Found`

---

## 1. Problem

Campus lost-and-found is fragmented across group chats and social posts. Given a **photo of a found item**, the system retrieves a **ranked list of likely matching lost-item reports** (gallery images + similarity scores). False positives are cheap (a student dismisses a wrong match); missing the true owner is the costly failure. Proposal success bar: true match in **Top-3 ≈ 80%** at a stated gallery size **N**.

## 2. System

| Piece | Choice |
| --- | --- |
| Baseline | ResNet-50 (ImageNet) pooled embedding + cosine NN |
| Proposed | CLIP ViT-B/32 (OpenAI weights) |
| Index | Brute-force cosine over L2-normalized vectors (N = 241) |
| Photo search | ResNet-50 or CLIP image embedding |
| Text search | CLIP text embedding against the same gallery, with a label bonus when the words match the caption or category. A color word such as "white" prefers that color of the named object. |
| Metadata | **Post-retrieve ablation only** (boost/filter by category/location/date) |
| Demo | Gradio app + Jupyter notebook |

## 3. Data stats (8 Dec 2026)

Public **Wikimedia Commons** images plus Anan's own phone photos. No Facebook; Reddit skipped. Web provenance: `data/DATA_SOURCES.md`. Own photos: `data/manifests/own_manifest.csv`.

| Stat | Web | Own photos | Combined |
| --- | ---: | ---: | ---: |
| Gallery size **N** | 232 | 9 | **241** |
| Query images | 165 | 13 | **178** |
| Manifest rows | 397 | 22 | **419** |

Combined gallery roles: hard 112 · labeled 62 · distractor 67.

**Hard groups (gallery):** black_bottle 36 · backpack 35 · keys 21 · earbuds_case 20. The own backpack is the extra backpack.

**Own items (9), each with a lost photo and one or more found photos:** black Adidas backpack, Casio calculator, eyeglasses, black headphones, beige headphones, green-case tablet, two-tone wallet, white Prime Student bottle, Citizen watch.

**Important limitation:** the 165 web queries are still documented center-crops of the same public photo as the gallery match. Those queries make the combined Top-3 look near-perfect. The 13 own photos are separate views (other side, other angle, screen on) and are the honest test. Location and date are still blank, so the metadata ablation has nothing new to use.

## 4. Models and evaluation protocol

1. Embed all gallery rows with ResNet-50 and (separately) CLIP ViT-B/32.  
2. For each query, rank the full gallery by cosine similarity.  
3. Report Top-1/3/5/10, MRR, always with **gallery size N**.  
4. Stratify queries into **hard** (non-empty `hard_group`) vs **easy**.  
5. Plot **Top-3 vs N** by truncating ranked lists.  
6. Optional metadata ablation: soft-boost or hard-filter by query `category` (location/date mostly empty on this batch).

Command:

```powershell
python scripts/run_full_eval.py --split both --device cpu
```

Artifacts: `artifacts/results/full_eval_both.json`, `full_eval_summary_both.csv`, `artifacts/results/plots/*.png`.

## 5. Metrics

### 5.1 Combined set (N = 241, 178 queries) — still mostly crops

The 165 web crops dominate this table. Treat it as a pipeline check, not the claim about real lost-and-found photos. Source: `artifacts/results/full_eval_summary_both.csv`.

| Model | Slice | Top-1 | Top-3 | MRR | n |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet-50 | overall | 0.989 | 0.994 | 0.992 | 178 |
| ResNet-50 | hard | 0.991 | 1.000 | 0.996 | 112 |
| ResNet-50 | easy | 0.985 | 0.985 | 0.985 | 66 |
| CLIP ViT-B/32 | overall | 0.978 | 0.994 | 0.986 | 178 |
| CLIP ViT-B/32 | hard | 0.982 | 1.000 | 0.991 | 112 |
| CLIP ViT-B/32 | easy | 0.970 | 0.985 | 0.978 | 66 |

Metadata boost/filter Δ Top-3 = 0. Location and date are empty.

### 5.2 Own phone photos only (N = 241, 13 queries) — the result to report

Same gallery. These queries are a different view of the same physical object. Source: `artifacts/results/full_eval_summary_own_photo_both.csv`.

| Model | Top-1 | Top-3 | MRR | n |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 | 0.923 | 0.923 | 0.926 | 13 |
| CLIP ViT-B/32 | 0.846 | 0.923 | 0.886 | 13 |

Both models clear the Top-3 ≈ 80% bar on this small set (12 of 13). The set has only 9 objects, so this is not a substitute for a larger multi-view collection.

**Text search** on those 13 captions (`artifacts/results/text_search_own_photo_both.csv`): CLIP Top-3 **0.923**, MRR **0.900**. The words are the short captions already stored with each photo.

**Place and date, after the photo match.** A soft boost of 0.05 does not move Top-3 (Δ = 0). Keeping only gallery photos that share the query's category and date does: Δ Top-3 = **+0.077** for both models. That is the calculator back, which is outside the top 3 visually and comes back once the search is limited to calculators reported on 2026-12-08. Location is still empty on the original 241 photos, so a place filter does not change this table. In the demo, a place or date typed into "Narrow by…" raises matching photos after the visual or text score.

## 6. Failure cases on the real photos

- **Calculator back vs front.** ResNet-50 rank 31, CLIP rank 57. The back does not look like the keypad. A second front photo, taken on a different counter, is rank 1 for both.
- **Tablet with the screen on.** ResNet-50 rank 1. CLIP rank 2, just behind a phone distractor. The closed green cover and the back match at rank 1 for both.
- **Other own queries are rank 1** for both models: backpack back, glasses side, both headphone pairs, wallet's other side, both extra bottle angles, and the second watch photo.
- **Crop shortcut remains in the combined table.** Near-identical web crops still hide those failures inside a 0.994 Top-3.

## 7. Ethics / privacy

- Store **images + short public captions + source URLs** only.  
- No private contacts, phones, emails; redact if present in captions.  
- Scraped social content (when added later) stays **course-private**; do not redistribute.  
- Incidental faces in object photos are not labeled as identities.

## 8. Demo

```powershell
python scripts/demo_app.py
# notebook:
jupyter notebook notebooks/demo.ipynb
```

Two ways to search the 241 lost-item photos:

- Type a description, such as `white water bottle`. CLIP compares the words with every gallery photo. Your white bottle is rank 1 for that phrase.
- Upload a picture, or pick a saved example. Choose ResNet-50 or CLIP.
- **Narrow by place** and **Narrow by date** are optional. Leave them blank and the order stays the visual or text ranking. Fill one in and photos with that place or date move up. Click a photo to see **Found at** and **Found on** when those were entered.
- **I found an item** saves a new photo, description, optional place, and date into the live gallery. Later text or photo searches can return it. These rows live in `data/manifests/submissions_manifest.csv`, separate from the 241-item eval set.

## 9. Still open before the 13 Dec 2026 write-up

1. Nine own objects is below the original goal of about 50 everyday items. Quote section 5.2, not the crop table in section 5.1, when claiming the 80% bar.
2. The original 241 photos have no place filled in, so a place filter cannot change that scored table. Date and category can, and section 5.2 records that.

## 10. Reproducibility map

| Path | Role |
| --- | --- |
| `configs/default.yaml` | Paths, models, k, N-curve, seeds |
| `data/manifests/manifest.csv` | Master manifest (web + own photos) |
| `data/manifests/own_manifest.csv` | Anan's 9 items |
| `scripts/embed_gallery.py` | Build indexes |
| `scripts/run_full_eval.py` | Full comparison + plots |
| `scripts/demo_app.py` | Gradio UI |
| `notebooks/demo.ipynb` | Notebook demo + metrics |
| `artifacts/embeddings/` | `gallery_resnet50.npz`, `gallery_clip.npz` |
| `artifacts/results/` | JSON/CSV/plots |
