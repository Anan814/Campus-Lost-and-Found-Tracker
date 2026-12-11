"""Top-k accuracy, MRR; always log gallery size N; support Top-k vs N curve."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


def _as_rank_lists(
    ranked_ids: Sequence[Sequence[str]],
) -> List[List[str]]:
    return [list(r) for r in ranked_ids]


def top_k_accuracy(
    ranked_ids: Sequence[Sequence[str]],
    true_ids: Sequence[str],
    k: int = 3,
    gallery_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Fraction of queries whose true item_id appears in top-k ranks."""
    ranks = _as_rank_lists(ranked_ids)
    if len(ranks) != len(true_ids):
        raise ValueError("ranked_ids and true_ids length mismatch")
    hits = 0
    for pred, truth in zip(ranks, true_ids):
        if truth in pred[:k]:
            hits += 1
    n_q = len(true_ids)
    acc = hits / n_q if n_q else 0.0
    out: Dict[str, Any] = {
        "metric": f"top_{k}_accuracy",
        "value": float(acc),
        "hits": hits,
        "n_queries": n_q,
        "k": k,
    }
    if gallery_size is not None:
        out["gallery_size"] = int(gallery_size)
    return out


def mean_reciprocal_rank(
    ranked_ids: Sequence[Sequence[str]],
    true_ids: Sequence[str],
    gallery_size: Optional[int] = None,
) -> Dict[str, Any]:
    """MRR over ranked item_id lists (1-indexed rank of first true match)."""
    ranks = _as_rank_lists(ranked_ids)
    if len(ranks) != len(true_ids):
        raise ValueError("ranked_ids and true_ids length mismatch")
    rrs: List[float] = []
    for pred, truth in zip(ranks, true_ids):
        rr = 0.0
        for i, pid in enumerate(pred):
            if pid == truth:
                rr = 1.0 / (i + 1)
                break
        rrs.append(rr)
    mrr = float(np.mean(rrs)) if rrs else 0.0
    out: Dict[str, Any] = {
        "metric": "mrr",
        "value": mrr,
        "n_queries": len(true_ids),
    }
    if gallery_size is not None:
        out["gallery_size"] = int(gallery_size)
    return out


def evaluate_retrieval(
    ranked_ids: Sequence[Sequence[str]],
    true_ids: Sequence[str],
    k_list: Sequence[int] = (1, 3, 5, 10),
    gallery_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Bundle Top-k + MRR and always attach gallery_size when provided."""
    results = {
        "gallery_size": int(gallery_size) if gallery_size is not None else None,
        "n_queries": len(true_ids),
        "top_k": {},
        "mrr": mean_reciprocal_rank(ranked_ids, true_ids, gallery_size=gallery_size),
    }
    for k in k_list:
        results["top_k"][k] = top_k_accuracy(
            ranked_ids, true_ids, k=k, gallery_size=gallery_size
        )
    return results


def evaluate_vs_n(
    full_ranked_ids: Sequence[Sequence[str]],
    true_ids: Sequence[str],
    n_values: Sequence[int],
    k_list: Sequence[int] = (1, 3, 5),
    full_gallery_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Eval Top-k / MRR as if gallery were truncated to each N.

    Assumes each ranked list is already ordered over the full gallery (or at
    least the first max(N) entries). Truncates each list to length N.
    """
    max_needed = max(n_values) if n_values else 0
    if full_gallery_size is not None and full_gallery_size < max_needed:
        # Still allow curve up to available N
        pass
    curve: List[Dict[str, Any]] = []
    for n in n_values:
        truncated = [list(r[:n]) for r in full_ranked_ids]
        # Effective gallery size for reporting
        eff_n = n
        if truncated:
            eff_n = min(n, max(len(r) for r in truncated) if truncated else n)
        # Prefer the requested N as the reported gallery size (experiment design)
        report_n = int(n)
        row = evaluate_retrieval(
            truncated, true_ids, k_list=k_list, gallery_size=report_n
        )
        row["requested_n"] = int(n)
        row["effective_rank_list_len"] = int(eff_n)
        curve.append(row)
    return curve
