# Campus Lost-and-Found Tracker (CS441)

Image retrieval: **found-item photo → ranked lost-item reports**.  
Baseline: **ResNet-50** embeddings + cosine NN. Proposed: **CLIP ViT-B/32** (image-only first).

Approved defaults (Anan, Nov 23, 2026): gallery **N ≈ 200–300**, report **Top-3 vs N**, hard cases (black bottles / keys / earbuds / backpacks), metadata as **post-retrieve ablation** only. Local/CPU first.

**GitHub:** https://github.com/Anan814/Campus-Lost-and-Found-Tracker (push approved Dec 10, 2026).

Draft write-up: [`docs/project-report.md`](docs/project-report.md)

## Layout

```
data/{raw,processed,gallery,queries,manifests}
src/{encoders,index,retrieve,metrics,splits}
configs/default.yaml
scripts/{embed_gallery,evaluate,run_full_eval,demo_app,scrape_public_images}.py
notebooks/demo.ipynb
docs/project-report.md
artifacts/{embeddings,results,results/plots}
```

## Setup

```powershell
cd C:\Users\Administrator\Documents\Artifical_Intelligence\Campus_Lost_and_Found
# Prefer Python 3.10–3.12 (3.11 used on this machine). Avoid 3.14 until torch wheels exist.
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

A `.venv` is already present on Anan’s machine. CPU is enough for the current gallery.

## Data

Collection: [`data/README.md`](data/README.md).  
Public web provenance: [`data/DATA_SOURCES.md`](data/DATA_SOURCES.md).

```powershell
python scripts/create_synthetic_mini.py          # tiny smoke set only
python scripts/scrape_public_images.py --target 220
python scripts/scrape_public_images.py --target 300 --resume
python scripts/build_combined_manifest.py
```

Combined gallery **N = 241** (232 Wikimedia photos + 9 of Anan's items) and **178** queries (165 web crops + 13 real found photos). The combined Top-3 stays near 0.994 because of the crops. On the 13 real photos, Top-3 is 0.923 for both models. See [`docs/project-report.md`](docs/project-report.md).

## Embed gallery

```powershell
python scripts/embed_gallery.py --model resnet50 --device cpu
python scripts/embed_gallery.py --model clip --device cpu
```

Writes `artifacts/embeddings/gallery_<model>.npz`.

## Full evaluation (ResNet vs CLIP)

Always logs **gallery size N**. Includes hard vs easy stratification, Top-3 vs N curve, metadata post-retrieve ablation stub, JSON/CSV + plots.

```powershell
python scripts/run_full_eval.py --split both --device cpu
python scripts/run_full_eval.py --split both --source own_photo --device cpu
```

The mixed command writes the crop-heavy table. `--source own_photo` writes the result to report: photo Top-3, text-search Top-3, and the place/date ablation, under `artifacts/results/full_eval_summary_own_photo_both.csv` and `text_search_own_photo_both.csv`.

Outputs:

- `artifacts/results/full_eval_both.json`
- `artifacts/results/full_eval_summary_both.csv`
- `artifacts/results/full_eval_<model>_both.json`
- `artifacts/results/plots/top3_vs_n_both.png`
- `artifacts/results/plots/overall_bars_both.png`
- `artifacts/results/plots/hard_vs_easy_both.png`

Quick single-model eval (legacy):

```powershell
python scripts/evaluate.py --model resnet50 --split both --curve
python scripts/evaluate.py --model clip --split both --curve
```

## Gradio demo

```powershell
python scripts/demo_app.py
```

Opens a local Gradio app (default `http://127.0.0.1:7860`). Search the gallery by a description such as `water bottle`, or upload a picture and choose ResNet-50 or CLIP. Text search uses CLIP. **I found an item** saves a photo plus a short description into the live gallery so a later search can return it. Those additions stay in `data/manifests/submissions_manifest.csv` and do not change the course eval set. The first load can take about a minute on CPU.

Optional flags: `--port 7860 --device cpu --no-preload`

## Demo notebook

```powershell
jupyter notebook notebooks/demo.ipynb
```

Runs a few sample queries, shows ranked images, and loads saved full-eval tables/plots when present.

## Smoke test

```powershell
python scripts/smoke_test.py
python scripts/smoke_test.py --clip
```
