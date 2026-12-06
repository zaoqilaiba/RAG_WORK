"""Offline sweep of dynamic rerank top-k truncation settings.

Reuses one reranker pass per query, then replays many truncation
(min_topk, gap_ratio, gap_abs) configurations against the same scores to
measure Recall@5/@10, Precision@5/@returned, NDCG@5/@10 and avg_returned.

No LLM/API calls. Read-only (does not write reports).
"""

from __future__ import annotations

import asyncio
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import get_settings
from src.db.base import session_scope
from src.db.repository import (
    child_dense_search,
    child_sparse_search,
    get_chunk_parents,
    get_documents_by_doc_ids,
)
from src.eval.metrics import (
    ndcg_at_k,
    precision_at_k,
    precision_at_returned,
    recall_at_k,
    recall_at_returned,
    reciprocal_rank,
)
from src.models.embedding import get_embedding_model
from src.models.reranker import get_reranker_model
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.schemas import Candidate


def _load_queries(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


async def _collect_query_state(query: str, settings) -> dict[str, Any]:
    """Run one query through retrieve+rerank, return scored children (untruncated)."""
    emb = get_embedding_model().encode([query])[0]
    async with session_scope() as session:
        dense = await child_dense_search(
            session, emb, settings.dense_top_k, ef_search=max(settings.ef_search_values)
        )
        sparse = await child_sparse_search(session, query, settings.sparse_top_k)
        fuse = reciprocal_rank_fusion(
            [_as_cands(dense, "dense"), _as_cands(sparse, "sparse")], k=settings.rrf_k
        )[: settings.fused_top_k]
        parent_ids = []
        child_meta = {}
        for c in fuse:
            child_meta[c.doc_id] = c.content
        parents = await get_chunk_parents(session, parent_ids)
        _ = parents

    pairs = [(query, c.content) for c in fuse]
    scores = get_reranker_model().score_pairs(pairs) if pairs else []
    scored = [c.model_copy(update={"score": float(s)}) for c, s in zip(fuse, scores, strict=True)]
    scored.sort(key=lambda x: x.score, reverse=True)
    return {"scored": scored}


def _as_cands(hits: list[dict], source: str) -> list[Candidate]:
    return [
        Candidate(
            doc_id=h["child_id"],
            title=h["child_id"],
            content=h["text"],
            score=h["score"],
            source=source,
            rank=i + 1,
        )
        for i, h in enumerate(hits)
    ]


async def _doc_ids_for_children(child_ids: list[str]) -> dict[str, list[str]]:
    """Map child chunk text back to source doc_ids via chunk_children table."""
    from sqlalchemy import select

    from src.db.models import ChunkChild

    if not child_ids:
        return {}
    async with session_scope() as session:
        res = await session.execute(
            select(ChunkChild.child_id, ChunkChild.source_doc_ids).where(
                ChunkChild.child_id.in_(child_ids)
            )
        )
        return {row[0]: list(row[1]) for row in res.all()}


def _apply_cut(scored: list[Candidate], min_k: int, max_k: int, gap_ratio: float, gap_abs: float) -> int:
    total = len(scored)
    if total == 0:
        return 0
    upper = min(max_k, total)
    lower = min(min_k, upper)
    for keep in range(lower, upper):
        prev = scored[keep - 1].score
        cur = scored[keep].score
        gabs = max(0.0, prev - cur)
        gratio = gabs / prev if prev > 1e-6 else 0.0
        if gabs >= gap_abs or gratio >= gap_ratio:
            return keep
    return upper


def _metrics(results: list[dict], relevant_map: dict[str, list[str]]) -> dict[str, float]:
    acc: dict[str, list[float]] = {
        "recall@5": [], "precision@5": [], "ndcg@5": [],
        "recall@10": [], "precision@10": [], "ndcg@10": [], "mrr": [],
        "precision@returned": [], "recall@returned": [], "avg_returned": [],
    }
    for r in results:
        ret = r["docs"]
        rel = set(relevant_map[r["qid"]])
        acc["recall@5"].append(recall_at_k(ret, rel, 5))
        acc["precision@5"].append(precision_at_k(ret, rel, 5))
        acc["ndcg@5"].append(ndcg_at_k(ret, rel, 5))
        acc["recall@10"].append(recall_at_k(ret, rel, 10))
        acc["precision@10"].append(precision_at_k(ret, rel, 10))
        acc["ndcg@10"].append(ndcg_at_k(ret, rel, 10))
        acc["mrr"].append(reciprocal_rank(ret, rel))
        acc["precision@returned"].append(precision_at_returned(ret, rel))
        acc["recall@returned"].append(recall_at_returned(ret, rel))
        acc["avg_returned"].append(len(ret))
    return {k: float(np.mean(v)) for k, v in acc.items()}


async def main() -> None:
    settings = get_settings()
    qfile = settings.eval_queries_file
    queries = _load_queries(qfile)
    relevant_map = {q["query_id"]: q["relevant_doc_ids"] for q in queries}

    states = []
    for q in queries:
        st = await _collect_query_state(q["query"], settings)
        all_child_ids = [c.doc_id for c in st["scored"]]
        st["child_to_docs"] = await _doc_ids_for_children(all_child_ids)
        st["qid"] = q["query_id"]
        states.append(st)
        print(f"scored {q['query_id']}", flush=True)

    grid = {
        "min_topk": [3, 5, 6, 7],
        "gap_ratio": [0.2, 0.35, 0.5, 0.7],
        "gap_abs": [0.2, 0.3, 0.5],
        "max_topk": [10],
    }
    combos = list(itertools.product(
        grid["min_topk"], grid["gap_ratio"], grid["gap_abs"], grid["max_topk"]
    ))

    rows = []
    for min_k, gratio, gabs, max_k in combos:
        results = []
        for st in states:
            keep = _apply_cut(st["scored"], min_k, max_k, gratio, gabs)
            kept = st["scored"][:keep]
            docs: list[str] = []
            for c in kept:
                for d in st["child_to_docs"].get(c.doc_id, []):
                    if d not in docs:
                        docs.append(d)
            docs = docs[: max_k]
            results.append({"qid": st["qid"], "docs": docs})
        m = _metrics(results, relevant_map)
        rows.append({"min_topk": min_k, "gap_ratio": gratio, "gap_abs": gabs, "max_topk": max_k, **m})

    rows.sort(key=lambda r: (r["recall@10"] + r["precision@returned"] * 0.02 + r["ndcg@10"]), reverse=True)
    out = Path("reports/rerank_sweep.json")
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n=== TOP 12 configs by (recall@10 + ndcg@10 + 0.02*precision@returned) ===")
    hdr = ("min", "ratio", "abs", "r@5", "p@5", "ndcg@5", "r@10", "p@10", "ndcg@10", "mrr", "p@ret", "r@ret", "avg_ret")
    print("  ".join(f"{h:>7}" for h in hdr))
    for r in rows[:12]:
        print("  ".join([
            f"{r['min_topk']:>7}", f"{r['gap_ratio']:>7}", f"{r['gap_abs']:>7}",
            f"{r['recall@5']:>7.4f}", f"{r['precision@5']:>7.4f}", f"{r['ndcg@5']:>7.4f}",
            f"{r['recall@10']:>7.4f}", f"{r['precision@10']:>7.4f}", f"{r['ndcg@10']:>7.4f}",
            f"{r['mrr']:>7.4f}", f"{r['precision@returned']:>7.4f}", f"{r['recall@returned']:>7.4f}",
            f"{r['avg_returned']:>7.2f}",
        ]))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
