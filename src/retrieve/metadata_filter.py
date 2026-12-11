"""Post-retrieve metadata ablation (not part of the core ML path).

Re-ranks or filters an already-ranked list using coarse metadata fields
such as category / location / date when present. Sparse fields are no-ops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RankedHit:
    item_id: str
    path: str
    score: float
    role: str = ""
    hard_group: str = ""
    category: str = ""
    location: str = ""
    date: str = ""


def _norm(value: Optional[str]) -> str:
    text = " ".join(str(value or "").split()).lower()
    if text in {"", "nan", "none", "nat"}:
        return ""
    return text


def _location_ok(query: str, value: str) -> bool:
    """True when no place was requested, or the stored place contains that text."""
    if not query:
        return True
    if not value:
        return False
    return query in value or value in query


def apply_metadata_filter(
    hits: Sequence[RankedHit],
    *,
    category: Optional[str] = None,
    location: Optional[str] = None,
    date_prefix: Optional[str] = None,
    mode: str = "boost",
    boost: float = 0.05,
) -> List[RankedHit]:
    """Filter or soft-boost ranked hits by metadata.

    mode:
      - "filter": keep only hits matching provided non-empty fields
      - "boost": add `boost` to score when a field matches, then re-sort
      - "off": return hits unchanged
    """
    if mode == "off":
        return list(hits)

    cat_q = _norm(category)
    loc_q = _norm(location)
    date_q = _norm(date_prefix)
    # If all query metadata empty → nothing to do
    if not any([cat_q, loc_q, date_q]):
        return list(hits)

    out: List[RankedHit] = []
    for h in hits:
        cat_ok = (not cat_q) or (_norm(h.category) == cat_q)
        loc_ok = _location_ok(loc_q, _norm(h.location))
        date_ok = (not date_q) or _norm(h.date).startswith(date_q)
        match = cat_ok and loc_ok and date_ok
        if mode == "filter":
            if match:
                out.append(h)
            continue
        # boost
        new_score = float(h.score) + (boost if match else 0.0)
        out.append(
            RankedHit(
                item_id=h.item_id,
                path=h.path,
                score=new_score,
                role=h.role,
                hard_group=h.hard_group,
                category=h.category,
                location=h.location,
                date=h.date,
            )
        )

    if mode == "boost":
        out.sort(key=lambda x: x.score, reverse=True)
    return out


def ablation_summary(
    ranked_before: Sequence[Sequence[str]],
    ranked_after: Sequence[Sequence[str]],
    true_ids: Sequence[str],
    k: int = 3,
) -> Dict[str, Any]:
    """Compare Top-k hit rate before vs after metadata post-process."""
    from ..metrics.retrieval_metrics import top_k_accuracy

    before = top_k_accuracy(ranked_before, true_ids, k=k)
    after = top_k_accuracy(ranked_after, true_ids, k=k)
    return {
        "k": k,
        "top_k_before": before["value"],
        "top_k_after": after["value"],
        "delta": float(after["value"] - before["value"]),
        "n_queries": len(true_ids),
        "note": "Provisional; metadata sparse on web batch (mostly category).",
    }
