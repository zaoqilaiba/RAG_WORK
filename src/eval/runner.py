"""Evaluation runner for baseline, enhanced and chunking experiments."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.db.base import init_db, session_scope
from src.db.repository import (
    child_dense_search,
    child_sparse_search,
    chunk_variant_dense_search,
    dense_search,
    ensure_indexes,
    get_chunk_parents,
    upsert_chunk_children,
    upsert_chunk_parents,
    upsert_chunk_variants,
)
from src.eval.chunking import (
    build_chunk_variants,
    build_parent_child_chunks,
    build_parent_summary,
)
from src.eval.judge import run_llm_judge
from src.eval.metrics import aggregate_results
from src.eval.report import write_report
from src.eval.schemas import EvalQuery, EvalResult
from src.models.embedding import get_embedding_model
from src.models.reranker import get_reranker_model
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.graph import run_retrieval
from src.retrieval.schemas import Candidate


def _load_json(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array file."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        msg = f"Expected JSON array in {path}"
        raise ValueError(msg)
    return data


async def run_baseline(
    queries: list[EvalQuery],
    ef_search: int | None = None,
) -> list[EvalResult]:
    """Run dense-only baseline retrieval."""
    settings = get_settings()
    effective_ef = ef_search or max(settings.ef_search_values)
    embeddings = get_embedding_model().encode([query.query for query in queries])
    results: list[EvalResult] = []

    for query, embedding in zip(queries, embeddings, strict=True):
        started = time.perf_counter()
        async with session_scope() as session:
            hits = await dense_search(
                session,
                embedding,
                settings.final_top_k,
                ef_search=effective_ef,
            )
        latency = (time.perf_counter() - started) * 1000
        results.append(
            EvalResult(
                query_id=query.query_id,
                retrieved_doc_ids=[hit["doc_id"] for hit in hits],
                relevant_doc_ids=query.relevant_doc_ids,
                retrieval_latency_ms=latency,
                end_to_end_latency_ms=latency,
                metadata={"ef_search": effective_ef},
            )
        )
    return results


async def run_enhanced(queries: list[EvalQuery]) -> list[EvalResult]:
    """Run the full hybrid + rerank retrieval workflow."""
    results: list[EvalResult] = []
    for query in queries:
        state = await run_retrieval(query.query, top_k=10)
        latency = dict(state.get("latency_ms", {}))
        retrieval_latency = sum(
            latency.get(key, 0.0)
            for key in (
                "child_dense_retrieve",
                "child_sparse_retrieve",
                "child_fusion",
                "parent_expand",
            )
        )
        results.append(
            EvalResult(
                query_id=query.query_id,
                retrieved_doc_ids=[item.doc_id for item in state.get("evidence", [])],
                relevant_doc_ids=query.relevant_doc_ids,
                retrieval_latency_ms=retrieval_latency,
                end_to_end_latency_ms=latency.get("total", retrieval_latency),
                metadata={
                    "answer": state.get("answer", ""),
                    "generation_mode": state.get("generation_mode", "extractive"),
                    "contexts": [
                        candidate.content
                        for candidate in state.get("reranked_candidates", [])
                    ],
                },
            )
        )
    return results


async def run_tuning(queries: list[EvalQuery]) -> dict[str, dict[str, float]]:
    """Evaluate dense retrieval for each configured ef_search value."""
    settings = get_settings()
    tuning: dict[str, dict[str, float]] = {}
    for ef in settings.ef_search_values:
        results = await run_baseline(queries, ef_search=ef)
        summary = aggregate_results(results)
        tuning[str(ef)] = {
            "recall@10": summary["recall@10"],
            "ndcg@10": summary["ndcg@10"],
            "retrieval_p50_ms": summary["retrieval_p50_ms"],
            "retrieval_p95_ms": summary["retrieval_p95_ms"],
        }
    return tuning


async def run_chunking_comparison(queries: list[EvalQuery]) -> dict[str, dict[str, float]]:
    """Compare original, fixed-window and hierarchical chunk variants."""
    settings = get_settings()
    documents = _load_json(settings.kb_documents_file)
    variants = build_chunk_variants(documents)
    embeddings = get_embedding_model().encode([variant["text"] for variant in variants])
    rows = []
    for variant, embedding in zip(variants, embeddings, strict=True):
        rows.append({**variant, "embedding": embedding})

    async with session_scope() as session:
        await upsert_chunk_variants(session, rows)
        await ensure_indexes(session, settings)

    query_embeddings = get_embedding_model().encode([query.query for query in queries])
    comparison: dict[str, dict[str, float]] = {}

    for variant_name in ("original", "fixed_window", "hierarchical"):
        results: list[EvalResult] = []
        for query, query_embedding in zip(queries, query_embeddings, strict=True):
            started = time.perf_counter()
            async with session_scope() as session:
                hits = await chunk_variant_dense_search(
                    session,
                    query_embedding,
                    variant_name,
                    settings.final_top_k,
                    ef_search=max(settings.ef_search_values),
                )
            latency = (time.perf_counter() - started) * 1000
            retrieved: list[str] = []
            for hit in hits:
                for doc_id in hit["source_doc_ids"]:
                    if doc_id not in retrieved:
                        retrieved.append(doc_id)
            results.append(
                EvalResult(
                    query_id=query.query_id,
                    retrieved_doc_ids=retrieved[: settings.final_top_k],
                    relevant_doc_ids=query.relevant_doc_ids,
                    retrieval_latency_ms=latency,
                    end_to_end_latency_ms=latency,
                )
            )
        summary = aggregate_results(results)
        comparison[variant_name] = {
            "recall@10": summary["recall@10"],
            "precision@10": summary["precision@10"],
            "mrr": summary["mrr"],
            "ndcg@10": summary["ndcg@10"],
            "retrieval_p50_ms": summary["retrieval_p50_ms"],
            "retrieval_p95_ms": summary["retrieval_p95_ms"],
        }
    return comparison


def _child_candidates(hits: list[dict[str, Any]], source: str) -> list[Candidate]:
    """Convert child search hits into fusion candidates."""
    candidates = []
    for hit in hits:
        candidates.append(
            Candidate(
                doc_id=hit["child_id"],
                title=hit["child_id"],
                content=hit["text"],
                score=hit["score"],
                source=source,  # type: ignore[arg-type]
                rank=hit.get("rank"),
            )
        )
    return candidates


def _expand_child_doc_ids(
    hits: list[dict[str, Any]],
    child_by_id: dict[str, dict[str, Any]],
    limit: int,
) -> list[str]:
    """Expand child hits into source document IDs."""
    retrieved: list[str] = []
    for hit in hits:
        child = child_by_id.get(hit["child_id"])
        if not child:
            continue
        for doc_id in child["source_doc_ids"]:
            if doc_id not in retrieved:
                retrieved.append(doc_id)
    return retrieved[:limit]


def _rank_parent_ids(parent_ids: list[str], scores: list[float]) -> list[str]:
    """Rank parent IDs by reranker scores."""
    return [
        parent_id
        for parent_id, _ in sorted(
            zip(parent_ids, scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def _expand_parent_doc_ids(
    ranked_ids: list[str],
    parent_rows_by_id: dict[str, dict[str, Any]],
    limit: int,
) -> list[str]:
    """Expand ranked parent IDs into source document IDs."""
    doc_ids: list[str] = []
    for parent_id in ranked_ids:
        parent = parent_rows_by_id.get(parent_id)
        if not parent:
            continue
        for doc_id in parent["source_doc_ids"]:
            if doc_id not in doc_ids:
                doc_ids.append(doc_id)
        if len(doc_ids) >= limit:
            break
    return doc_ids[:limit]


async def run_parent_child_comparison(queries: list[EvalQuery]) -> dict[str, dict[str, float]]:
    """Evaluate parent-child retrieval with dense-only and hybrid+rerank modes."""
    settings = get_settings()
    documents = _load_json(settings.kb_documents_file)
    parents, children = build_parent_child_chunks(documents)
    child_by_id = {child["child_id"]: child for child in children}

    embedding_model = get_embedding_model()
    parent_rows = [
        {**parent, "embedding": embedding}
        for parent, embedding in zip(
            parents, embedding_model.encode([parent["text"] for parent in parents]), strict=True
        )
    ]
    child_rows = [
        {**child, "embedding": embedding}
        for child, embedding in zip(
            children, embedding_model.encode([child["text"] for child in children]), strict=True
        )
    ]

    async with session_scope() as session:
        await upsert_chunk_parents(session, parent_rows)
        await upsert_chunk_children(session, child_rows)
        await ensure_indexes(session, settings)

    query_embeddings = embedding_model.encode([query.query for query in queries])
    results: dict[str, list[EvalResult]] = {
        "parent_child_dense": [],
        "parent_child_hybrid_rerank_full": [],
        "parent_child_hybrid_rerank_summary": [],
    }

    for query, query_embedding in zip(queries, query_embeddings, strict=True):
        started = time.perf_counter()
        async with session_scope() as session:
            dense_hits = await child_dense_search(
                session,
                query_embedding,
                settings.dense_top_k,
                ef_search=max(settings.ef_search_values),
            )
        dense_elapsed = (time.perf_counter() - started) * 1000

        dense_docs = _expand_child_doc_ids(
            dense_hits, child_by_id, settings.final_top_k
        )
        results["parent_child_dense"].append(
            EvalResult(
                query_id=query.query_id,
                retrieved_doc_ids=dense_docs,
                relevant_doc_ids=query.relevant_doc_ids,
                retrieval_latency_ms=dense_elapsed,
                end_to_end_latency_ms=dense_elapsed,
            )
        )

        fusion_started = time.perf_counter()
        async with session_scope() as session:
            sparse_hits = await child_sparse_search(
                session, query.query, settings.sparse_top_k
            )
            fused = reciprocal_rank_fusion(
                [
                    _child_candidates(dense_hits, "dense"),
                    _child_candidates(sparse_hits, "sparse"),
                ],
                k=settings.rrf_k,
            )[: settings.fused_top_k]

            parent_scores: dict[str, tuple[float, str]] = {}
            for candidate in fused:
                child = child_by_id.get(candidate.doc_id)
                if not child:
                    continue
                parent_id = child["parent_id"]
                if parent_id not in parent_scores or candidate.score > parent_scores[parent_id][0]:
                    parent_scores[parent_id] = (candidate.score, candidate.doc_id)

            ordered_parent_ids = [
                parent_id
                for parent_id, _ in sorted(
                    parent_scores.items(), key=lambda item: item[1][0], reverse=True
                )
            ][: settings.fused_top_k]
            parent_rows_by_id = await get_chunk_parents(session, ordered_parent_ids)
        fusion_elapsed = (time.perf_counter() - fusion_started) * 1000
        hybrid_retrieval_latency = dense_elapsed + fusion_elapsed

        full_pairs = []
        summary_pairs = []
        usable_parent_ids = []
        for parent_id in ordered_parent_ids:
            parent = parent_rows_by_id.get(parent_id)
            best_child_id = parent_scores.get(parent_id, (0.0, ""))[1]
            best_child = child_by_id.get(best_child_id)
            if not parent or not best_child:
                continue
            full_pairs.append(
                (
                    query.query,
                    f"{parent['text']}\n\nMost relevant child:\n{best_child['text']}",
                )
            )
            summary_pairs.append(
                (
                    query.query,
                    "Policy summary:\n"
                    f"{build_parent_summary(parent)}\n\n"
                    f"Most relevant child:\n{best_child['text']}",
                )
            )
            usable_parent_ids.append(parent_id)

        rerank_started = time.perf_counter()
        full_scores = get_reranker_model().score_pairs(full_pairs)
        full_rerank_elapsed = (time.perf_counter() - rerank_started) * 1000
        full_docs = _expand_parent_doc_ids(
            _rank_parent_ids(usable_parent_ids, full_scores),
            parent_rows_by_id,
            settings.final_top_k,
        )
        results["parent_child_hybrid_rerank_full"].append(
            EvalResult(
                query_id=query.query_id,
                retrieved_doc_ids=full_docs,
                relevant_doc_ids=query.relevant_doc_ids,
                retrieval_latency_ms=hybrid_retrieval_latency,
                end_to_end_latency_ms=hybrid_retrieval_latency + full_rerank_elapsed,
            )
        )

        rerank_started = time.perf_counter()
        summary_scores = get_reranker_model().score_pairs(summary_pairs)
        summary_rerank_elapsed = (time.perf_counter() - rerank_started) * 1000
        summary_docs = _expand_parent_doc_ids(
            _rank_parent_ids(usable_parent_ids, summary_scores),
            parent_rows_by_id,
            settings.final_top_k,
        )
        results["parent_child_hybrid_rerank_summary"].append(
            EvalResult(
                query_id=query.query_id,
                retrieved_doc_ids=summary_docs,
                relevant_doc_ids=query.relevant_doc_ids,
                retrieval_latency_ms=hybrid_retrieval_latency,
                end_to_end_latency_ms=hybrid_retrieval_latency + summary_rerank_elapsed,
            )
        )

    comparison: dict[str, dict[str, float]] = {}
    for name, variant_results in results.items():
        summary = aggregate_results(variant_results)
        comparison[name] = {
            "recall@10": summary["recall@10"],
            "precision@10": summary["precision@10"],
            "mrr": summary["mrr"],
            "ndcg@10": summary["ndcg@10"],
            "retrieval_p50_ms": summary["retrieval_p50_ms"],
            "retrieval_p95_ms": summary["retrieval_p95_ms"],
        }
    return comparison


async def run_evaluation() -> dict[str, Any]:
    """Run the complete evaluation suite and write reports."""
    settings = get_settings()
    await init_db()
    async with session_scope() as session:
        await ensure_indexes(session, settings)

    queries = [
        EvalQuery.model_validate(raw)
        for raw in _load_json(settings.eval_queries_file)
    ]

    baseline_results = await run_baseline(queries)
    enhanced_results = await run_enhanced(queries)
    judge_cases = [
        {
            "query": query.query,
            "contexts": result.metadata.get("contexts", []),
            "answer": result.metadata.get("answer", ""),
        }
        for query, result in zip(queries, enhanced_results, strict=True)
    ]
    data = {
        "baseline": aggregate_results(baseline_results),
        "enhanced": aggregate_results(enhanced_results),
        "llm_judge": await run_llm_judge(judge_cases),
        "tuning": await run_tuning(queries),
        "chunking": await run_chunking_comparison(queries),
        "parent_child": await run_parent_child_comparison(queries),
        "generation_mode": (
            enhanced_results[0].metadata.get("generation_mode", "extractive")
            if enhanced_results
            else "extractive"
        ),
        "query_count": len(queries),
    }
    write_report(data, settings)
    return data
