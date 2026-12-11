# REFERENCE ONLY — Video slide outline (not for Gradescope)

> **Do not submit this file or any AI-built deck as your slides.**  
> Course rule: you may **not** use AI to generate the video or slides.  
> Rebuild these slides **by hand** in the official Google template:  
> https://docs.google.com/presentation/d/1cy_dxJFKcs51mai0wgnU9meGDtrwhdhP/edit?usp=sharing  
> Then record yourself. Matching spoken lines: `docs/video-script.md`.

**Project:** Campus Lost-and-Found Tracker · Anan Rahman (`arahm21`) · CS 441 FA2026  
**Target:** 5–6 min (≤ 6:00)  
**Honest headline numbers:** own phone photos, gallery **N = 241**, Top-3 **0.923** (12/13) for ResNet-50 **and** CLIP · ResNet Top-1 **0.923** · CLIP Top-1 **0.846**  
**Inflated (say only as caveat):** combined/crop Top-3 **~0.994**

**Local plot paths** (paste your own screenshots into Google Slides):

| Prefer for results | Path under project root |
| --- | --- |
| Own-photo bars | `artifacts/results/plots/overall_bars_own_photo_both.png` |
| Own-photo Top-3 vs N | `artifacts/results/plots/top3_vs_n_own_photo_both.png` |
| Inflated contrast only | `artifacts/results/plots/overall_bars_both.png` |

Optional HTML flip-through (same content): `docs/video-slides-reference.html`

---

## Slide 1 — Title

| | |
| --- | --- |
| **Timing** | 0:00–0:15 |
| **Title** | Campus Lost-and-Found Tracker |
| **Bullets** | Anan Rahman (`arahm21`) · CS 441 Applied Machine Learning · Fall 2026 · Found photo → ranked lost-item matches |
| **Screenshot to paste** | None (or one clean product photo of a bottle/backpack — your own) |
| **Speaker note** | Script § Title: introduce name + one-sentence project (image embeddings → ranked gallery). |

---

## Slide 2 — Motivation

| | |
| --- | --- |
| **Timing** | 0:15–1:10 (~1 min with Slide 2 only; optional 5s photo aside) |
| **Title** | Motivation |
| **Bullets** | Lost-and-found is scattered across chats / social posts · App: photograph a found item → short ranked list of likely owners · Users: campus students (lose or find something) · False positives cheap; missing the true owner is the real failure · Why ML: same object, different phone / angle / lighting / background |
| **Screenshot to paste** | Optional: 2–3 of **your** own photos of the same item from different angles (`data/gallery/own/`, `data/queries/own/`) |
| **Speaker note** | Script § Motivation — problem, users, failure model, why not a database lookup. |

---

## Slide 3 — ML task (inputs / outputs)

| | |
| --- | --- |
| **Timing** | 1:10–1:40 |
| **Title** | Machine learning task |
| **Bullets** | **In:** found-item photo (± text, category / place / date) · **Out:** ranked gallery reports + cosine similarity scores · Success bar: true match in **Top-3 ≈ 80%** at a stated gallery size **N** · Metrics: Top-k retrieval accuracy, MRR · Always report **N** |
| **Screenshot to paste** | Simple diagram you draw: Query image → Encoder → Ranked list (no AI art required) |
| **Speaker note** | Script § ML task — formalize I/O and Top-3≈80% @ N. |

---

## Slide 4 — Input / output example

| | |
| --- | --- |
| **Timing** | 1:40–2:05 |
| **Title** | Example: input → top-3 |
| **Bullets** | Query: real second-view phone photo (not a crop) · Gallery search with ResNet-50 or CLIP · Show ranks 1–3 + scores · Prefer a success case (backpack back, glasses side, white bottle) |
| **Screenshot to paste** | Gradio result for one **own** query (`python scripts/demo_app.py` → upload/sample → Search). Or notebook cell from `notebooks/demo.ipynb` |
| **Speaker note** | Script § “Here’s one input/output example…” — point at true match in top-3. |

---

## Slide 5 — Data

| | |
| --- | --- |
| **Timing** | 2:05–2:50 |
| **Title** | Data (self-designed eval — not Kaggle / benchmark) |
| **Bullets** | Gallery **N = 241** (Wikimedia curated + **9** own items) · Roles: labeled, hard look-alikes, distractors · Own set: 13 found queries (different views) · **Limitation:** many web queries are **center crops** of the same photo → artificially easy · Honest eval = own multi-view phone photos · Still short of ~50 items × 2–4 views |
| **Screenshot to paste** | Tiny table of counts (N, own items, hard groups) — type it; optional hard-group bar from notes |
| **Speaker note** | Script § Data — self-designed set, crop limitation, own photos are the honest test. |

---

## Slide 6 — Baseline vs proposed

| | |
| --- | --- |
| **Timing** | 2:50–3:40 |
| **Title** | Baseline vs proposed |
| **Bullets** | **Baseline:** ResNet-50 (ImageNet) pooled embedding + cosine NN · **Proposed:** CLIP ViT-B/32 vision (image-only first), same retrieval · Frozen pretrained encoders (not trained from scratch) · L2-normalize before cosine · Metadata (place/date) = optional **post-retrieve** ablation, not core model |
| **Screenshot to paste** | Two-column comparison you type; optional tiny architecture sketch |
| **Speaker note** | Script § Baseline vs proposed — fair same-protocol comparison. |

---

## Slide 7 — Results (own photos — report these)

| | |
| --- | --- |
| **Timing** | 3:40–4:25 |
| **Title** | Results — own phone photos (honest) |
| **Bullets** | Gallery **N = 241** · **13** own queries · ResNet-50: Top-1 **0.923**, Top-3 **0.923**, MRR ≈ **0.926** · CLIP ViT-B/32: Top-1 **0.846**, Top-3 **0.923**, MRR ≈ **0.886** · Both: **12 / 13** in Top-3 → clears ~80% on this **small** set (9 objects) · Not a large-scale claim |
| **Screenshot to paste** | `artifacts/results/plots/overall_bars_own_photo_both.png` and/or `artifacts/results/plots/top3_vs_n_own_photo_both.png` · Source CSV: `artifacts/results/full_eval_summary_own_photo_both.csv` |
| **Speaker note** | Script § Results — say N and Top-3 **0.923** out loud; stress small n. |

---

## Slide 8 — Caveat (inflated crop metrics)

| | |
| --- | --- |
| **Timing** | 4:25–4:45 |
| **Title** | Caveat — crop metrics are inflated |
| **Bullets** | Combined/web crop table Top-3 ≈ **0.994** · **Provisional / inflated** — queries are near-duplicates of gallery images · Do **not** treat as proof the problem is solved · Use only to show the pipeline runs |
| **Screenshot to paste** | Optional: `artifacts/results/plots/overall_bars_both.png` with a big red/bold label you add: **INFLATED — crops** |
| **Speaker note** | Script § Provisional callout — one clear disclaimer, then move on. |

---

## Slide 9 — Failure case

| | |
| --- | --- |
| **Timing** | 4:45–5:05 |
| **Title** | Failure: calculator back vs front |
| **Bullets** | Back-of-calculator query: ResNet ≈ rank **31**, CLIP ≈ rank **57** · Front view of same item: rank **1** for both · Appearance change / distractors still break retrieval · Optional: category+date filter can recover some misses (Δ Top-3 +0.077 on own set); place fields still sparse |
| **Screenshot to paste** | Your calculator **back** query + top hits from Gradio (or side-by-side back vs front photos from `data/queries/own/`, `data/gallery/own/`) |
| **Speaker note** | Script § Failure case — qualitative story + ranks; keep short. |

---

## Slide 10 — Conclusions

| | |
| --- | --- |
| **Timing** | 5:05–5:25 |
| **Title** | Conclusions |
| **Bullets** | PoC works for genuine second-view campus photos · At Top-3, ResNet ≈ CLIP on this small own set — **don’t** claim CLIP is clearly better yet · Always report gallery size **N** · Next: more real multi-view photos, fewer crop shortcuts, richer place/date · Demo path: photo (± text) search in Gradio |
| **Screenshot to paste** | None |
| **Speaker note** | Script § Conclusion — ship story + next steps. |

---

## Slide 11 — Demo title (optional)

| | |
| --- | --- |
| **Timing** | 5:10–5:15 (title card) then **SCREEN** Gradio until ~5:55 |
| **Title** | Live demo (Gradio) |
| **Bullets** | `python scripts/demo_app.py` → `http://127.0.0.1:7860` · Text: `white water bottle` · Photo: own found sample + ResNet or CLIP · Optional Narrow by place/date · “I found an item” = live gallery only (not frozen eval) |
| **Screenshot to paste** | None on slide — switch to browser after this card |
| **Speaker note** | Script § Optional demo — ≤ 1 minute; stop before 6:00. |

---

## Slide 12 — Thanks / links

| | |
| --- | --- |
| **Timing** | 5:55–6:00 |
| **Title** | Thanks |
| **Bullets** | Anan Rahman · CS 441 · Code + data links in written report · Rebuild note: slides for Gradescope come from the **official Google template**, not this reference |
| **Screenshot to paste** | None (leave blank for your future GitHub / Drive URL after you publish) |
| **Speaker note** | Script § Close — thank you + name. |

---

## Rebuild checklist (Anan)

1. Open official Google slide template → File → Make a copy.  
2. Create ~11–12 slides using titles above; type bullets yourself.  
3. Paste **your** screenshots from `artifacts/results/plots/` and Gradio.  
4. Practice with `docs/video-script.md` (and optionally `docs/video-slides-reference.html`).  
5. Record yourself; upload public video link to report template §5.  
6. **Never** upload this markdown/HTML (or an AI-exported .pptx) as the course slides.
