#!/usr/bin/env python3
"""Full provisional eval: ResNet-50 vs CLIP ViT-B/32.

Reports Top-k, MRR, gallery N, hard vs easy stratification, Top-3 vs N curve,
optional metadata post-retrieve ablation. Saves JSON/CSV + plots under artifacts/.

Metrics on the current web batch are PROVISIONAL / INFLATED when queries are
documented crops of the same source photo.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.encoders import build_encoder
from src.index import EmbeddingIndex
from src.metrics import evaluate_retrieval, evaluate_vs_n
from src.retrieve import Retriever
from src.retrieve.metadata_filter import (
    RankedHit,
    ablation_summary,
    apply_metadata_filter,
)
from src.demo_search import _keyword_bonus
from src.splits import load_manifest, query_frame

def _cell(value: object) -> str:
    text = " ".join(str(value or "").split())
    if text.lower() in {"", "nan", "none", "nat"}:
        return ""
    if " " in text and text[:1].isdigit():
        text = text.split(" ", 1)[0]
    return text


PROVISIONAL_NOTE = (
    "PROVISIONAL / INFLATED: many queries are documented crops of the same "
    "public source photo as the gallery match. Replace with real multi-view "
    "photos before claiming Top-3 ≈ 80%."
)


def _build_encoder(name: str, cfg: Dict[str, Any], device: str):
    if name == "resnet50":
        return build_encoder("resnet50", device=device, l2_normalize=True)
    clip_cfg = cfg.get("models", {}).get("clip", {})
    return build_encoder(
        "clip",
        device=device,
        l2_normalize=True,
        model_name=clip_cfg.get("name", "ViT-B-32"),
        pretrained=clip_cfg.get("pretrained", "openai"),
    )


def _rank_queries(
    retriever: Retriever,
    qdf: pd.DataFrame,
    root: Path,
    gallery_meta: Dict[str, dict],
) -> Tuple[List[List[str]], List[str], List[str], List[List[RankedHit]]]:
    ranked_ids: List[List[str]] = []
    true_ids: List[str] = []
    strata: List[str] = []
    full_hits: List[List[RankedHit]] = []

    for _, row in qdf.iterrows():
        qpath = root / row["image_path"]
        result = retriever.retrieve(qpath, k=retriever.gallery_size)
        q_rel = str(row["image_path"]).replace("\\", "/")
        hits: List[RankedHit] = []
        ids: List[str] = []
        for iid, p, score, role, hg in zip(
            result.ranked_item_ids,
            result.ranked_paths,
            result.scores,
            result.ranked_roles,
            result.ranked_hard_groups,
        ):
            rel = str(p).replace("\\", "/")
            if rel == q_rel:
                continue
            meta = gallery_meta.get(rel, {})
            hits.append(
                RankedHit(
                    item_id=str(iid),
                    path=rel,
                    score=float(score),
                    role=str(role or meta.get("role") or ""),
                    hard_group=str(hg or meta.get("hard_group") or ""),
                    category=_cell(meta.get("category")),
                    location=_cell(meta.get("location")),
                    date=_cell(meta.get("date")),
                )
            )
            ids.append(str(iid))
        ranked_ids.append(ids)
        true_ids.append(str(row["item_id"]))
        hg = str(row.get("hard_group") or "").strip()
        strata.append("hard" if hg else "easy")
        full_hits.append(hits)
    return ranked_ids, true_ids, strata, full_hits


def _subset(
    ranked_ids: Sequence[Sequence[str]],
    true_ids: Sequence[str],
    strata: Sequence[str],
    want: str,
) -> Tuple[List[List[str]], List[str]]:
    r, t = [], []
    for ids, truth, s in zip(ranked_ids, true_ids, strata):
        if s == want:
            r.append(list(ids))
            t.append(truth)
    return r, t


def _metrics_row(
    model: str,
    slice_name: str,
    metrics: Dict[str, Any],
    provisional: bool = True,
) -> Dict[str, Any]:
    top = metrics.get("top_k") or {}
    return {
        "model": model,
        "slice": slice_name,
        "gallery_size": metrics.get("gallery_size"),
        "n_queries": metrics.get("n_queries"),
        "top1": (top.get(1) or top.get("1") or {}).get("value"),
        "top3": (top.get(3) or top.get("3") or {}).get("value"),
        "top5": (top.get(5) or top.get("5") or {}).get("value"),
        "top10": (top.get(10) or top.get("10") or {}).get("value"),
        "mrr": (metrics.get("mrr") or {}).get("value"),
        "provisional": provisional,
    }


def _plot_vs_n(curves: Dict[str, List[Dict[str, Any]]], out_path: Path, title: str) -> None:
    """Plot Top-3 vs N for each model.

    Uses distinct linestyles/markers so identical series (common when Top-3 is
    invariant under prefix truncation for N>=3) remain visible instead of one
    solid line covering the other.
    """
    styles = [
        {"color": "#1f77b4", "linestyle": "-", "marker": "o", "linewidth": 2.0},
        {"color": "#ff7f0e", "linestyle": "--", "marker": "s", "linewidth": 2.0},
        {"color": "#2ca02c", "linestyle": "-.", "marker": "^", "linewidth": 2.0},
        {"color": "#d62728", "linestyle": ":", "marker": "D", "linewidth": 2.0},
    ]
    plt.figure(figsize=(7.2, 4.4))
    series_ys: List[List[float]] = []
    for i, (model, curve) in enumerate(curves.items()):
        xs = [row["gallery_size"] for row in curve]
        ys = [
            float((row["top_k"].get(3) or row["top_k"].get("3") or {}).get("value", 0.0))
            for row in curve
        ]
        series_ys.append(ys)
        style = styles[i % len(styles)]
        plt.plot(xs, ys, label=model, markersize=7, **style)
    # Caption when all plotted series are numerically identical (expected under
    # prefix-truncation Top-3 vs N for N >= 3).
    if len(series_ys) >= 2 and all(ys == series_ys[0] for ys in series_ys[1:]):
        y0 = series_ys[0][0] if series_ys[0] else 0.0
        plt.annotate(
            f"curves overlap: both Top-3={y0:.3f} at every sampled N",
            xy=(0.98, 0.08),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#444444",
        )
    plt.xlabel("Gallery size N")
    plt.ylabel("Top-3 accuracy")
    plt.title(title)
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def _plot_model_bars(summary_df: pd.DataFrame, out_path: Path, title: str) -> None:
    overall = summary_df[summary_df["slice"] == "overall"]
    if overall.empty:
        return
    models = overall["model"].tolist()
    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - width / 2, overall["top3"].astype(float), width, label="Top-3")
    ax.bar(x + width / 2, overall["mrr"].astype(float), width, label="MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_hard_easy(summary_df: pd.DataFrame, out_path: Path, title: str) -> None:
    sub = summary_df[summary_df["slice"].isin(["hard", "easy"])]
    if sub.empty:
        return
    pivot = sub.pivot(index="model", columns="slice", values="top3")
    ax = pivot.plot(kind="bar", figsize=(7.2, 4.4), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Top-3 accuracy")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.figure.tight_layout()
    ax.figure.savefig(out_path, dpi=140)
    plt.close(ax.figure)


def _metadata_ablation(
    full_hits: List[List[RankedHit]],
    true_ids: List[str],
    qdf: pd.DataFrame,
    mode: str = "boost",
) -> Dict[str, Any]:
    before_ids = [[h.item_id for h in hits] for hits in full_hits]
    after_ids: List[List[str]] = []
    for hits, (_, row) in zip(full_hits, qdf.iterrows()):
        filtered = apply_metadata_filter(
            hits,
            category=_cell(row.get("category")) or None,
            location=_cell(row.get("location")) or None,
            date_prefix=_cell(row.get("date")) or None,
            mode=mode,
        )
        after_ids.append([h.item_id for h in filtered])
    summary = ablation_summary(before_ids, after_ids, true_ids, k=3)
    summary["mode"] = mode
    summary["fields_used"] = ["category", "location", "date"]
    # How often query metadata is non-empty
    def _nonempty(col: str) -> int:
        if col not in qdf.columns:
            return 0
        return int(qdf[col].astype("string").fillna("").str.strip().ne("").sum())

    n_cat = _nonempty("category")
    n_loc = _nonempty("location")
    summary["queries_with_category"] = n_cat
    summary["queries_with_location"] = n_loc
    return summary


def _rank_text(encoder, index: EmbeddingIndex, gallery_meta: Dict[str, dict], qdf: pd.DataFrame):
    """Rank the gallery with the same CLIP text score the demo uses."""
    ranked_ids: List[List[str]] = []
    true_ids: List[str] = []
    for _, row in qdf.iterrows():
        query = _cell(row.get("text"))
        if not query:
            continue
        vec = np.asarray(encoder.encode_text(query), dtype=np.float32)
        scores = index.embeddings @ vec
        tokens = [tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if len(tok) > 2]
        best: Dict[str, float] = {}
        for i, clip_score in enumerate(scores.tolist()):
            rel = str(index.image_paths[i]).replace("\\", "/")
            meta = gallery_meta.get(rel, {})
            total = float(clip_score) + _keyword_bonus(meta, index.hard_groups[i], tokens)
            item_id = str(index.item_ids[i])
            prev = best.get(item_id)
            if prev is None or total > prev:
                best[item_id] = total
        ranked_ids.append(
            [item_id for item_id, _score in sorted(best.items(), key=lambda pair: pair[1], reverse=True)]
        )
        true_ids.append(str(row["item_id"]))
    return ranked_ids, true_ids


def eval_model(
    model: str,
    cfg: Dict[str, Any],
    device: str,
    qdf: pd.DataFrame,
    gallery_meta: Dict[str, dict],
    k_list: Sequence[int],
    n_curve: Sequence[int],
) -> Dict[str, Any]:
    index_path = ROOT / cfg["paths"]["embeddings_dir"] / f"gallery_{model}.npz"
    if not index_path.exists():
        raise SystemExit(f"Missing {index_path}. Run embed_gallery.py --model {model}")
    index = EmbeddingIndex.load(index_path)
    enc = _build_encoder(model, cfg, device)
    retriever = Retriever(enc, index)
    print(f"\n=== {model} | gallery N={index.gallery_size} | queries={len(qdf)} ===")
    sources = set(qdf["source"].astype("string").fillna("")) if "source" in qdf.columns else set()
    if sources != {"own_photo"}:
        print(PROVISIONAL_NOTE)

    ranked_ids, true_ids, strata, full_hits = _rank_queries(
        retriever, qdf, ROOT, gallery_meta
    )
    N = index.gallery_size
    overall = evaluate_retrieval(ranked_ids, true_ids, k_list=k_list, gallery_size=N)
    hard_r, hard_t = _subset(ranked_ids, true_ids, strata, "hard")
    easy_r, easy_t = _subset(ranked_ids, true_ids, strata, "easy")
    hard_m = evaluate_retrieval(hard_r, hard_t, k_list=k_list, gallery_size=N) if hard_t else None
    easy_m = evaluate_retrieval(easy_r, easy_t, k_list=k_list, gallery_size=N) if easy_t else None

    max_len = max((len(r) for r in ranked_ids), default=0)
    curve_ns = [n for n in n_curve if n <= max_len] or ([max_len] if max_len else [])
    curve = evaluate_vs_n(ranked_ids, true_ids, n_values=curve_ns, k_list=k_list, full_gallery_size=N)

    meta_boost = _metadata_ablation(full_hits, true_ids, qdf, mode="boost")
    meta_filter = _metadata_ablation(full_hits, true_ids, qdf, mode="filter")
    text_metrics = None
    if model == "clip":
        text_ranked, text_true = _rank_text(enc, index, gallery_meta, qdf)
        if text_true:
            text_metrics = evaluate_retrieval(
                text_ranked, text_true, k_list=k_list, gallery_size=N
            )

    payload = {
        "model": model,
        "provisional_note": PROVISIONAL_NOTE,
        "gallery_size": N,
        "n_queries": len(true_ids),
        "n_hard": len(hard_t),
        "n_easy": len(easy_t),
        "overall": overall,
        "hard": hard_m,
        "easy": easy_m,
        "vs_n_curve": curve,
        "metadata_ablation": {"boost": meta_boost, "filter": meta_filter},
        "text_search": text_metrics,
    }

    # Console summary
    def _fmt(m: Optional[Dict[str, Any]]) -> str:
        if not m:
            return "n/a"
        t3 = (m["top_k"].get(3) or m["top_k"].get("3") or {}).get("value", 0)
        mrr = m["mrr"]["value"]
        return f"Top-3={t3:.3f} MRR={mrr:.3f} (n={m['n_queries']})"

    print(f"  overall: {_fmt(overall)}")
    print(f"  hard:    {_fmt(hard_m)}")
    print(f"  easy:    {_fmt(easy_m)}")
    print(f"  metadata boost Δ Top-3: {meta_boost['delta']:+.3f}")
    print(f"  metadata filter Δ Top-3: {meta_filter['delta']:+.3f}")
    if text_metrics:
        print(f"  text search: {_fmt(text_metrics)}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Full ResNet vs CLIP provisional eval")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--split", choices=["val", "test", "both"], default="both")
    parser.add_argument("--models", nargs="+", default=["resnet50", "clip"])
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--source",
        default="",
        help="If set, score only queries with this manifest source, e.g. own_photo",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = args.device or cfg.get("device", "cpu")
    k_list = list(cfg.get("retrieval", {}).get("k", [1, 3, 5, 10]))
    n_curve = list(cfg.get("gallery", {}).get("n_curve", [50, 100, 150, 200, 250, 300]))

    manifest_path = ROOT / cfg["paths"]["manifest"]
    df = load_manifest(manifest_path)
    splits = ["val", "test"] if args.split == "both" else [args.split]
    qdf = query_frame(df, splits=splits)
    if args.source:
        qdf = qdf[qdf["source"].astype("string").fillna("") == args.source].reset_index(drop=True)
    if qdf.empty:
        raise SystemExit(f"No queries for splits={splits} source={args.source or 'all'}")

    gallery_meta: Dict[str, dict] = {}
    for _, row in df[df["split"] == "gallery"].iterrows():
        gallery_meta[str(row["image_path"]).replace("\\", "/")] = row.to_dict()

    out_dir = ROOT / cfg["paths"]["results_dir"]
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{args.source}_{args.split}" if args.source else args.split
    headline = bool(args.source == "own_photo")
    all_payloads: Dict[str, Any] = {
        "provisional_note": None if headline else PROVISIONAL_NOTE,
        "headline": "own photos" if headline else "mixed web crops plus own photos",
        "split": args.split,
        "source": args.source or "all",
        "models": {},
    }
    summary_rows: List[Dict[str, Any]] = []
    curves: Dict[str, List[Dict[str, Any]]] = {}

    for model in args.models:
        payload = eval_model(model, cfg, device, qdf, gallery_meta, k_list, n_curve)
        all_payloads["models"][model] = payload
        summary_rows.append(_metrics_row(model, "overall", payload["overall"], provisional=not headline))
        if payload["hard"]:
            summary_rows.append(_metrics_row(model, "hard", payload["hard"], provisional=not headline))
        if payload["easy"]:
            summary_rows.append(_metrics_row(model, "easy", payload["easy"], provisional=not headline))
        curves[model] = payload["vs_n_curve"]

        # Per-model JSON
        model_json = out_dir / f"full_eval_{model}_{tag}.json"
        with open(model_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"  wrote {model_json}")

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / f"full_eval_summary_{tag}.csv"
    summary_df.to_csv(summary_csv, index=False)

    text_rows = []
    for model, payload in all_payloads["models"].items():
        text_metrics = payload.get("text_search")
        if text_metrics:
            text_rows.append(_metrics_row(model, "text", text_metrics, provisional=not headline))
    if text_rows:
        text_csv = out_dir / f"text_search_{tag}.csv"
        pd.DataFrame(text_rows).to_csv(text_csv, index=False)
        print(f"Wrote {text_csv}")

    combined_json = out_dir / f"full_eval_{tag}.json"
    with open(combined_json, "w", encoding="utf-8") as f:
        json.dump(all_payloads, f, indent=2)

    plot_title = "Own photos" if headline else "Mixed set (mostly crop queries)"
    _plot_vs_n(curves, plots_dir / f"top3_vs_n_{tag}.png", f"{plot_title}: Top-3 vs N")
    _plot_model_bars(summary_df, plots_dir / f"overall_bars_{tag}.png", f"{plot_title}: Top-3 / MRR")
    _plot_hard_easy(summary_df, plots_dir / f"hard_vs_easy_{tag}.png", f"{plot_title}: hard vs easy Top-3")

    print("\n=== SUMMARY CSV ===")
    print(summary_df.to_string(index=False))
    print(f"\nWrote {combined_json}")
    print(f"Wrote {summary_csv}")
    print(f"Plots under {plots_dir}")
    if headline:
        print("Headline result: own photos only. The mixed crop table is full_eval_summary_both.csv.")
    else:
        print(PROVISIONAL_NOTE)


if __name__ == "__main__":
    main()
