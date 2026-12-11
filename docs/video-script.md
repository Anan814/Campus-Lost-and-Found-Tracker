# CS441 Final Project Video Script — Campus Lost-and-Found Tracker

**Speaker:** Anan Rahman (`arahm21`)  
**Target length:** 5–6 minutes (do **not** exceed 6:00)  
**Course rule:** You may **not** use AI to generate the video or slides. Build slides yourself from the [course Google slide template](https://docs.google.com/presentation/d/1cy_dxJFKcs51mai0wgnU9meGDtrwhdhP/edit?usp=sharing). This file is **script + cues only**.  
**Numbers policy:** Prefer **own phone photos** (N = 241 gallery, 13 queries). Label any combined/crop numbers as **provisional / inflated**.

---

## Walkthrough checklist (before you hit Record)

Do these in order. Aim for one continuous take or 2–3 clean cuts.

1. **Slides ready (human-made):** Duplicate the course Google slide template. Suggested slide titles: Title; Motivation; ML task + I/O; Data; Baseline vs Proposed; Results (own photos); Failure case; Conclusion; (optional Demo title). Insert **your own** screenshots of plots from `artifacts/results/plots/` — do not ask an AI to generate slide art.
2. **Open project & venv:**
   ```powershell
   cd C:\Users\Administrator\Documents\Artifical_Intelligence\Campus_Lost_and_Found
   .\.venv\Scripts\Activate.ps1
   ```
3. **Open Gradio early** (first load can take ~1 minute on CPU):
   ```powershell
   python scripts/demo_app.py
   ```
   Browser: `http://127.0.0.1:7860`. Leave it running.
4. **Pre-stage demo inputs (recommended):**
   - Text box ready: `white water bottle` (or `white Prime bottle`).
   - Sample / upload ready: one **own** found photo that ranks well (e.g. backpack back, glasses side, or white bottle angle) — avoid leading with the calculator **back** shot unless you want a failure demo.
   - Optional second clip: calculator back to show a miss, then mention category/date narrow.
5. **Have plots visible** (for screen share or already on slides):
   - Prefer: `artifacts/results/plots/overall_bars_own_photo_both.png`
   - Prefer: `artifacts/results/plots/top3_vs_n_own_photo_both.png`
   - Optional contrast (say “inflated”): `overall_bars_both.png`
6. **Numbers card** (print or sticky note beside camera):
   - Gallery **N = 241**
   - Own photos: Top-3 **0.923** (12 of 13) for **both** ResNet-50 and CLIP; ResNet Top-1 **0.923**, CLIP Top-1 **0.846**
   - Combined/crop table Top-3 **~0.994** → say **provisional / inflated** only
7. **Recording setup:** Screen + face (or slides + voiceover). Public upload later (YouTube/Drive). Paste link into report template §5.
8. **Cut order if multi-take:** (1) Motivation → (2) ML/data/models slides → (3) Results slides → (4) Gradio demo ≤60s → (5) one-line wrap. Trim to ≤6:00.

---

## Timed script (~5:40)

Spoken lines are meant to be read nearly verbatim. Bracket cues tell you what to show.

### 0:00–0:15 — Title

**[SLIDE: Title — “Campus Lost-and-Found Tracker” · Anan Rahman · CS 441 FA2026]**

> Hi, I’m Anan Rahman. This is my CS 441 final project: a campus lost-and-found tracker that matches a photo of a found item to a gallery of lost-item reports using image embeddings.

---

### 0:15–1:10 — Motivation (~1 minute)  
*Course section: Describe and motivate the application*

**[SLIDE: Motivation / problem]**

> Campus lost-and-found is scattered across chats and social posts. If you find a water bottle or backpack, it’s hard to know who it belongs to, and posting everywhere is slow.
>
> The application idea is simple: photograph a found item, search a gallery of lost reports, and return a short ranked list of likely matches so the finder can contact the right owner.
>
> The intended users are students. You’d use it when you lose something or when you find something on campus. False matches are cheap—you can dismiss them—but missing the true owner is the failure we care about.
>
> Why machine learning? The same physical object looks different across phones, angles, lighting, and backgrounds. A database lookup on filenames or exact pixels won’t work. We need similarity in a learned feature space.

**[Optional SCREEN: 2–3 of your own photos of the same item from different angles — 5 seconds]**

---

### 1:10–3:40 — ML problem, examples, data, baseline vs proposed (~2.5 minutes)  
*Course section: ML problem + I/O examples + data + baseline/proposed*

**[SLIDE: ML task — inputs / outputs]**

> Formally, the input is a query photo of a found item—optionally with a short text description or metadata like category, place, or date. The output is a ranked list of gallery lost-item images with cosine similarity scores. Success means the true matching item appears in the top three roughly eighty percent of the time, at a stated gallery size N.

**[SLIDE or SCREEN: one input → top-3 output example]**  
*Cue: On Gradio or a screenshot, show a successful own-photo query (e.g. white bottle or backpack). Point to rank 1–3.*

> Here’s one input/output example. I upload a found-item photo—different angle from the lost report. The system returns the top matches; the true item should appear near the top with a similarity score.

**[SLIDE: Data collection]**

> For data: I built a self-designed evaluation set—not a Kaggle or standard ML benchmark. The gallery has **two hundred forty-one** images. Most are public Wikimedia Commons photos I curated as labeled items, hard look-alikes, and distractors, with a documented provenance file. I also added **nine** of my own everyday objects with lost and found photos from my phone.
>
> Important limitation: many of the web query images are **center crops** of the same source photo as the gallery match. That makes retrieval artificially easy and **inflates** metrics. The honest test is my real multi-view phone photos. I still have fewer than the original plan of about fifty items with two to four views each.

**[SLIDE: Baseline vs proposed]**

> Baseline: ResNet-50 ImageNet embeddings with nearest-neighbor cosine search. Proposed: CLIP ViT-B/32 vision encoder, image-only first, same retrieval setup so the comparison is fair. Both indexes are L2-normalized. I also keep metadata as a post-retrieve ablation—optional place or date narrowing—not as the core model.
>
> I do not train from scratch; I use frozen pretrained encoders and evaluate retrieval quality.

---

### 3:40–5:10 — Results & conclusions (~1.5 minutes)  
*Course section: key results and conclusions*

**[SLIDE: Results table — OWN PHOTOS ONLY]**  
*Show numbers clearly. Say them aloud.*

> Results—please note gallery size **N equals two hundred forty-one**. On **thirteen** of my own found photos against that gallery: both ResNet-50 and CLIP reach Top-3 of **zero point nine two three**—that’s twelve of thirteen—so they clear the roughly eighty percent bar on this small set. ResNet Top-1 is zero point nine two three; CLIP Top-1 is zero point eight four six. Mean reciprocal rank is about zero point nine three for ResNet and zero point eight nine for CLIP.

**[SLIDE: plot — overall_bars_own_photo_both.png or top3_vs_n_own_photo_both.png]**

> I’m showing the own-photo comparison plot here. With only nine objects, this is promising but not a large-scale claim.

**[SLIDE: “Provisional / inflated” callout]**

> If I include the web crop queries, Top-3 jumps to about **zero point nine nine**—that number is **provisional and inflated** because queries are near-duplicates of gallery images. I do **not** treat that as evidence the problem is solved.

**[SLIDE: Failure case — calculator back]**

> A real failure: the calculator photographed from the **back** ranks poorly—ResNet around rank thirty-one, CLIP worse—while a second front-view photo ranks first. Visually similar distractors and big appearance changes still break retrieval. Metadata filters can help sometimes—for example restricting to calculators on a given date—but location fields are still sparse on the original gallery.

**[SLIDE: Conclusion]**

> Conclusion: a frozen ResNet baseline and CLIP proposed system both work as a proof of concept for campus item retrieval when the found photo is a genuine second view. On my small real set they’re similar at Top-3. I would **not** claim CLIP is clearly better yet. Next steps are more real multi-view photos, fewer crop shortcuts, and richer place/date metadata. For now, the final approach I’d ship in a demo is CLIP or ResNet photo search plus optional text search in the Gradio app, with N always reported.

---

### 5:10–5:55 — Optional demo (≤ 1 minute)  
*Course section: optional application demo*

**[SCREEN: Gradio at http://127.0.0.1:7860]**

> Quick demo. Gallery size is two hundred forty-one items.

**[CLICK: Text search — type `white water bottle` → Submit]**

> Text search with CLIP: I type “white water bottle,” and my white bottle rises to the top.

**[CLICK: Photo search — pick sample or upload own found photo → choose ResNet-50 or CLIP → Search]**

> Photo search: I upload a found photo, choose ResNet or CLIP, and get a ranked gallery with scores. Optional “Narrow by place or date” can boost matching metadata after the visual score.

**[Optional CLICK: “I found an item” — mention only, don’t wait for slow save unless ready]**

> There’s also an “I found an item” form that adds a photo to the live gallery for later search. That path is separate from the frozen course eval set.

---

### 5:55–6:00 — Close

**[SLIDE: Title or Thank you + code link placeholder]**

> Thanks for watching. Code and data links are in the written report. Again—I’m Anan Rahman, CS 441 campus lost-and-found tracker.

**Stop before 6:00.**

---

## Slide checklist (build yourself from the Google template)

| # | Slide | On-screen must-haves |
| --- | --- | --- |
| 1 | Title | Project name, your name, course, term |
| 2 | Motivation | Problem + user + why ML (short bullets) |
| 3 | ML I/O | Query image → ranked list + scores; Top-3≈80% @ N |
| 4 | Example I/O | One screenshot: query + top-3 |
| 5 | Data | N=241; web + 9 own items; **crop limitation** called out |
| 6 | Models | ResNet-50 baseline vs CLIP ViT-B/32 proposed |
| 7 | Results | Own-photo table; N=241; Top-3=0.923 both |
| 8 | Caveat | Combined ~0.994 = provisional/inflated |
| 9 | Failure | Calculator back ranks poorly |
| 10 | Conclusion | PoC works; need more real multi-view data |
| 11 | (Optional) Demo | “Live Gradio” title card before screen share |

Do **not** generate these slides with AI image/slide tools. Type bullets and paste your screenshots.

---

## What to say if you run long

Cut in this order: optional “I found an item” sentence → second plot → text-search demo → failure rank numbers (keep the qualitative failure). Never cut the **N=241**, **own-photo Top-3=0.923**, and **crop metrics are inflated** lines.

## After recording

1. Upload to YouTube or Drive; set link to **publicly viewable**.  
2. Paste URL into the official report template §5.  
3. Submit report + indicate graded pages on Gradescope (code RV8DEW) with a **valid code link**.
