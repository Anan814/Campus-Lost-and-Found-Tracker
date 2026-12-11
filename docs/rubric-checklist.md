# CS441 Final Project Rubric Checklist — Campus Lost-and-Found Tracker

**Author:** Anan Rahman (`arahm21`)  
**Course:** CS 441 Applied Machine Learning (FA2026)  
**Due:** Sunday, Dec 13, 2026, 11:59pm (America/Chicago) — **cannot be late**  
**Local code:** `C:\Users\Administrator\Documents\Artifical_Intelligence\Campus_Lost_and_Found`  
**Sources mapped:** official Final Project Assignment (course Google Doc), report template, practice/final proposal answers, staff feedback (Nguyen Khoi Hoang), `docs/implementation-plan.md`, `docs/project-report.md`, local artifacts  

**Legend**

| Status | Meaning |
| --- | --- |
| **MET** | Requirement satisfied with usable evidence now |
| **PARTIAL** | Started or present but incomplete / weak / must be caveated |
| **NOT MET** | Missing or would risk the checklist penalty if submitted as-is |

**Honesty note (read first):** Combined Top-3 ≈ 0.994 on N=241 is **inflated** by Wikimedia **center-crop** queries (near-duplicates of gallery images). The honest slice is **own phone photos** (13 queries, 9 items): Top-3 = **0.923** for ResNet-50 and CLIP at N=241. Do **not** present crop metrics as the claim that the Top-3 ≈ 80% bar is solved for real found/lost photos. Proposal target was ~50 items × 2–4 views; own set is still far below that.

---

## A. Official project instructions (assignment body)

### A1. Proof-of-concept application that uses ML

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A1.1 | Create a PoC application using ML for a problem of interest | **MET** | Gradio demo (`scripts/demo_app.py`) + notebook (`notebooks/demo.ipynb`): found photo → ranked lost-item gallery | Production “ping owner” / notifications out of scope (OK per assignment: minimal UI allowed) |
| A1.2 | Emphasis on ML; minimal interface OK | **MET** | Embedding retrieval pipeline (ResNet-50, CLIP) + Gradio/notebook | — |
| A1.3 | May leverage existing data, but **final model evaluation uses data you collect** | **PARTIAL** | Own phone photos: 9 gallery + 13 queries; eval slice `full_eval_summary_own_photo_both.csv` | Final eval still dominated if you quote combined crop table; scrape is CC web images you curated, not Anan-photographed multi-view at scale (~50 items) |

### A2. Skills the project must demonstrate

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A2.1 | Identify which problems can be solved with ML | **MET** | Proposal + report §1: angle/lighting/background variation needs embeddings, not exact lookup | Restate clearly in Gradescope report template |
| A2.2 | Find sources of data and annotation | **PARTIAL** | Wikimedia Commons scrape + own photos; manifests; `data/DATA_SOURCES.md` | Reddit/Facebook distractors from proposal skipped; annotation is mostly role/hard_group/item_id, not rich labels |
| A2.3 | Choose model families likely to be effective | **MET** | Baseline ResNet-50 NN; proposed CLIP ViT-B/32 (approved defaults) | Text fusion deferred (optional in proposal) |
| A2.4 | Design evaluations for model selection and efficacy | **PARTIAL** | Top-k, MRR, gallery size N, hard/easy, Top-3 vs N, own-photo slice, metadata ablation | Crop-query protocol undermines selection story if treated as primary; little hyperparameter search beyond model choice |

### A3. Planning — describe & motivate the application

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A3.1 | What does the app do? What problem? | **MET** | Match found photo to lost reports via image similarity | Fill official report template §1 Motivation (draft exists in `docs/project-report.md`) |
| A3.2 | Intended user & use case / benefit | **MET** | Campus students; faster than social posts | Copy into Gradescope template |
| A3.3 | ML component: inputs/outputs; models to evaluate | **MET** | Image (± optional text/metadata); ranked list + scores; ResNet vs CLIP | Confidence threshold in proposal is only lightly used in demo/eval |
| A3.4 | How collect data / annotations; external complements | **PARTIAL** | Plan + scrape + 9 own items documented | Scale to ~50× multi-view; social L&F posts incomplete |
| A3.5 | Quantitative eval for train/val (accuracy, RMSE, prefs, etc.) | **MET** | Top-1/3/5/10 + MRR with N logged | Prefer validating on real multi-view, not crops |

### A4. Development — collect, train/vary, evaluate & compare

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A4.1 | Create data collection/annotation pipeline **and collect data** | **PARTIAL** | Scripts: scrape, build manifest, own_manifest; gallery N=241 | Proposal volume (~50 items × 2–4 views) **not** met; crop-queries are a synthetic pairing shortcut |
| A4.2 | Train models while varying key design decisions | **PARTIAL** | Two encoders; image-only; metadata post-retrieve ablation; text search in demo | No fine-tuning; limited hyperparameter sweeps; CLIP text fusion not in core proposed path |
| A4.3 | Evaluate, tabulate/plot; which models significantly better | **PARTIAL** | CSV/JSON + plots under `artifacts/results/`; own-photo table shows similar Top-3 (0.923 both) | No significance tests; on crops models are ceilinged so “which is better” is not meaningful; on own photos ResNet slightly higher Top-1 |

### A5. Reporting — report + 5–6 minute video structure

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A5.1 | Complete **official report template** | **PARTIAL** | Draft narrative `docs/project-report.md` | Must paste into Gradescope Google Doc template sections; group attribution fields |
| A5.2 | Video ~1 min: describe & motivate application | **NOT MET** | Script provided: `docs/video-script.md` | Anan must **record himself**; no AI video |
| A5.3 | Video 2–3 min: ML problem/approach; 1–2 I/O examples; data collection; baseline + proposed | **NOT MET** | Script covers this | Same — Anan records |
| A5.4 | Video 1–2 min: key results & conclusions supporting final approach | **NOT MET** | Script with provisional labels | Same |
| A5.5 | Optional ≤1 min demo | **NOT MET** | Script Gradio cues | Same |
| A5.6 | Use course **video slide template**; ≤6 minutes | **NOT MET** | Cues map to template sections | Anan builds slides from Google template **by hand** |
| A5.7 | **May not use AI to generate the video or slides** | **MET** *(for this agent’s deliverables)* | This checklist + `video-script.md` are **script + cues only**; no video/slide images generated | Anan must not use AI video/slide generators when recording |

### A6. Hard data restriction (benchmark / Kaggle)

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A6.1 | Final evaluation must **not** use a benchmark / Kaggle / pre-made ML dataset | **MET** *(intent)* | Eval set is self-curated Commons images + own photos; not ImageNet/Kaggle L&F | Keep claiming this explicitly; do not switch test set to a public retrieval benchmark |
| A6.2 | Online sources OK if **you** define the ML problem/eval | **MET** | Wikimedia used as distractors/labeled items with your manifest roles | Document that crop-queries are your design choice (and a limitation) |
| A6.3 | Any resource OK for **training**; eval set designed by you | **MET** | Pretrained ResNet/CLIP weights; gallery/queries are project-defined | — |

### A7. Quantitative comparison required

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A7.1 | Must quantitatively compare approaches | **PARTIAL** | Side-by-side ResNet vs CLIP tables + plots | Primary comparison polluted by crop inflation; own-photo n=13 is thin |
| A7.2 | Prefer ground-truth comparison | **MET** | Known `item_id` match for Top-k/MRR | — |

### A8. Submission instructions

| ID | Requirement | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| A8.1 | Submit report template to Gradescope (RV8DEW); once per group; add members; mark pages | **NOT MET** | Local draft only | Upload + page mapping before Dec 13 |
| A8.2 | Acknowledgments, group contributions | **NOT MET** | Solo project — still must list attribution | Fill §6 of template |
| A8.3 | **Link to code** (required; no valid link → not graded) | **NOT MET** | Code is local only; **no git remote / GitHub link yet** (prefs: push later) | Push private/public repo or Drive zip link and paste URL |
| A8.4 | Link to data or data-card if confidential | **PARTIAL** | `data/DATA_SOURCES.md` + manifests locally | Publish data card / repo path or anonymized sample + card |
| A8.5 | Due Dec 13 11:59pm; no late days | — | Calendar constraint | Finish video + Gradescope upload |

---

## B. Gradescope scoring rubric (165 available / 150 target)

### B1. Problem Description — 15 pts

| ID | Criterion | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| B1.1 | Goal and motivation clearly stated [5] | **MET** *(content ready)* | Proposal + report §1 | Paste into template |
| B1.2 | Use case well explained [5] | **MET** *(content ready)* | Students; found/lost campus moments | Paste into template |
| B1.3 | Formulation as ML problem clear [5] | **MET** *(content ready)* | Query image → ranked gallery IDs / scores; Top-k & MRR | Paste into template |

### B2. ML Approach — 40 pts

| ID | Criterion | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| B2.1 | Design explained/justified for ≥ baseline + one approach [5] | **MET** | ResNet-50 + CLIP ViT-B/32; cosine NN; L2-normalize | Expand training/HP wording for template (“pretrained, frozen embeddings”) |
| B2.2 | Training approach & hyperparameters well explained [5] | **PARTIAL** | Frozen pretrained encoders; k for Top-k; device; N-curve | Document embedding dim, preprocess, any threshold; limited HP search story |
| B2.3 | Quality / innovation [15 avg … 30 excellent] | **PARTIAL** | Hard groups, distractors, Top-3 vs N, Gradio text+photo+submit, metadata ablation | Crop shortcut hurts “innovation/quality” narrative; scale of real multi-view hurts effort claim |

### B3. Data — 40 pts

| ID | Criterion | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| B3.1 | Data sources & collection process explained [5] | **PARTIAL** | DATA_SOURCES + own photos documented | Explain crop-query method honestly; social scrape gap |
| B3.2 | Curation / train-val-test organization explained [5] | **PARTIAL** | Manifests, roles, splits fields, own vs web | Cleaner item-level holdout story; freeze eval protocol in report |
| B3.3 | Quality / effort / innovation [15 avg … 30 excellent] | **PARTIAL** | Scrape pipeline + hard groups + some real photos | **Gap:** not ~50 items × 2–4 real views; crop-pairs inflate metrics; staff asked for many distractors + hard cases (partially done on web) |

### B4. Experiments & Analysis — 40 pts

| ID | Criterion | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| B4.1 | Results clearly presented [10] | **PARTIAL** | Tables/plots exist; report draft §5 | Lead with **own-photo** table; label combined as provisional |
| B4.2 | Conclusions well-justified [10] | **PARTIAL** | Failures (calculator back, tablet screen) documented | Do not conclude “CLIP solves 80%” from crop Top-3=1.0 |
| B4.3 | Thoroughness / innovation [10 avg … 20 excellent] | **PARTIAL** | Hard/easy, vs-N, metadata, text search | Significance; larger real test; distractor-heavy curves on real queries |

### B5. Video — 30 pts

| ID | Criterion | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| B5.1 | Describes required components [10] | **NOT MET** | Script ready | Recorded video + public link in report §5 |
| B5.2 | Overall clarity/quality [10 avg … 20 excellent] | **NOT MET** | — | Anan records from script; human-made slides |

### B6. Checklist penalties

| ID | Penalty item | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| B6.1 | Project requirements not met (e.g. test data from ML source): **−20** | **MET** *(avoided so far)* | Self-designed eval | Don’t replace test set with a Kaggle/benchmark retrieval set |
| B6.2 | No group attribution/contributions: **−10** | **NOT MET** | Solo — still must write contributions | Fill template §6 |
| B6.3 | Link to code or data missing: **−30** | **NOT MET** | No public code URL | Push + link before submit |

---

## C. Proposal commitments + staff feedback (must bake into report/video)

| ID | Commitment / feedback | Status | Evidence | What’s missing |
| --- | --- | --- | --- | --- |
| C1 | True match in Top-3 ≈ 80% | **PARTIAL** | Own photos Top-3 **0.923** (12/13) at N=241; combined crop Top-3 **0.994** is **not** a fair claim | Larger multi-view set; report N always |
| C2 | Baseline ResNet-50 NN vs proposed CLIP (± text) | **MET** *(image-only)* | Both implemented & compared | Optional text fusion deferred; text search exists in demo |
| C3 | ~50 items × 2–4 photos (angles/lighting) | **NOT MET** | **9** own items; web “pairs” often crop-of-same | Anan multi-view photo campaign |
| C4 | Scrape campus L&F posts as distractors | **PARTIAL** | Wikimedia distractors (67); no Facebook/Reddit | More realistic campus posts if time |
| C5 | Held-out test; known match pairs | **PARTIAL** | Own-photo + web queries held in query role | Crop leakage vs true multi-view |
| C6 | Staff: many distractors; **always report gallery size N** | **MET** | N=241 logged in eval artifacts | Keep saying N in video/report |
| C7 | Staff: hard cases (e.g. several black bottles) | **PARTIAL** | Hard groups in gallery (bottles/backpacks/keys/earbuds) | Own-photo hard slice tiny (n_hard=1 in CSV) |
| C8 | Metrics: Top-k + MRR | **MET** | Eval harness | — |

---

## D. Report template sections (Gradescope Doc)

| Section | Status | Notes |
| --- | --- | --- |
| §1 Motivation / Use case / Formalize ML | **PARTIAL** | Content in draft report; not yet in official template submission |
| §2 Approach design + optional innovation | **PARTIAL** | Needs frozen-encoder / HP write-up |
| §3 Data design + innovation/effort | **PARTIAL** | Must disclose crop-query limitation and own-photo scale |
| §4 Experiments + conclusions + thoroughness | **PARTIAL** | Prefer §5.2 own-photo numbers; label §5.1 provisional |
| §5 Video link | **NOT MET** | Record + paste public URL |
| §6 Code link / data link / citations / contributions | **NOT MET** | Code link critical |

---

## E. Course policy constraints (recording)

| ID | Constraint | Status | Notes |
| --- | --- | --- | --- |
| E1 | Do not use AI to generate **video** | **Agent: compliant** | We supply `docs/video-script.md` only |
| E2 | Do not use AI to generate **slides** | **Agent: compliant** | Anan copies Google slide template and fills manually |
| E3 | 5–6 minutes; don’t exceed 6 | **Pending recording** | Timed script targets ~5:30–5:45 |

---

## F. Overall readiness snapshot

| Area | Verdict |
| --- | --- |
| ML system + demo | **Ready enough** for PoC |
| Honest quantitative story | **Fragile** until crop metrics are demoted and/or more real multi-view photos added |
| Official Gradescope report | **Not submitted**; draft exists |
| Video | **Not recorded**; script ready |
| Code/data links | **Blocking** (−30 if missing) |
| Proposal data scale | **Short** (9 vs ~50 items) |

### Highest-priority gaps before Dec 13

1. **Publish a code link** (and data card / data link).  
2. **Record the video yourself** from `docs/video-script.md`; build slides from the course Google template (no AI video/slides).  
3. **Fill the official report template**; lead with own-photo metrics; label crop metrics provisional.  
4. **Optional but strongly recommended:** more real multi-view photos to replace crop-queries and strengthen Data + Experiments scores.  
5. List solo contributions / acknowledgments to avoid −10.

---

## Evidence path quick map

| Artifact | Path |
| --- | --- |
| Draft report | `docs/project-report.md` (store + local project) |
| Implementation plan | `docs/implementation-plan.md` |
| Video script | `docs/video-script.md` |
| Eval (combined) | `artifacts/results/full_eval_summary_both.csv` |
| Eval (own photos) | `artifacts/results/full_eval_summary_own_photo_both.csv` |
| Plots | `artifacts/results/plots/*_own_photo_both.png`, `*_both.png` |
| Demo | `python scripts/demo_app.py` |
| Data provenance | `data/DATA_SOURCES.md` |
