"""Nodes for the LangGraph retrieval workflow."""

from __future__ import annotations

import re
import time
from typing import Any

from src.config import get_settings
from src.db.base import session_scope
from src.db.repository import (
    child_dense_search,
    child_sparse_search,
    dense_search,
    get_documents_by_doc_ids,
    sparse_search,
)
from src.models.embedding import get_embedding_model
from src.models.llm import get_deepseek_generator
from src.models.reranker import get_reranker_model
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.schemas import Candidate, Evidence, RetrievalState

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "with",
}


def _candidates(raw: list[dict[str, Any]]) -> list[Candidate]:
    """Convert repository rows into Candidate models."""
    return [Candidate.model_validate(row) for row in raw]


def _with_latency(state: RetrievalState, key: str, value: float) -> dict:
    """Return a state patch that preserves all latency measurements."""
    latency = dict(state.get("latency_ms", {}))
    latency[key] = round(value, 3)
    return {"latency_ms": latency}


async def translate_query(state: RetrievalState) -> dict:
    """Translate a CJK query into English for retrieval."""
    started = time.perf_counter()
    translated = await get_deepseek_generator().translate(state["query"])
    retrieval_query = translated or state["query"]
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "retrieval_query": retrieval_query,
        **_with_latency(state, "query_translation", elapsed),
    }


async def embed_query(state: RetrievalState) -> dict:
    """Embed the query with the local dense model."""
    started = time.perf_counter()
    vector = get_embedding_model().encode([state["retrieval_query"]])[0]
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "query_embedding": vector,
        **_with_latency(state, "embedding", elapsed),
    }


async def dense_retrieve(state: RetrievalState) -> dict:
    """Retrieve dense candidates from pgvector."""
    settings = get_settings()
    ef_search = state.get("ef_search") or settings.ef_search_values[0]
    started = time.perf_counter()
    async with session_scope() as session:
        rows = await dense_search(
            session,
            state["query_embedding"],
            settings.dense_top_k,
            ef_search=ef_search,
        )
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "dense_candidates": _candidates(rows),
        **_with_latency(state, "dense_retrieve", elapsed),
    }


async def sparse_retrieve(state: RetrievalState) -> dict:
    """Retrieve sparse candidates from PostgreSQL full-text search."""
    settings = get_settings()
    started = time.perf_counter()
    async with session_scope() as session:
        rows = await sparse_search(session, state["query"], settings.sparse_top_k)
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "sparse_candidates": _candidates(rows),
        **_with_latency(state, "sparse_retrieve", elapsed),
    }


async def rrf_fuse(state: RetrievalState) -> dict:
    """Fuse dense and sparse rankings using RRF."""
    settings = get_settings()
    started = time.perf_counter()
    fused = reciprocal_rank_fusion(
        [state.get("dense_candidates", []), state.get("sparse_candidates", [])],
        k=settings.rrf_k,
    )[: settings.fused_top_k]
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "fused_candidates": fused,
        **_with_latency(state, "fusion", elapsed),
    }


async def rerank(state: RetrievalState) -> dict:
    """Rerank fused candidates with the local cross-encoder."""
    settings = get_settings()
    started = time.perf_counter()
    candidates = state.get("fused_candidates", [])
    pairs = [
        (state["query"], f"{candidate.title}\n{candidate.content}")
        for candidate in candidates
    ]
    scores = get_reranker_model().score_pairs(pairs)
    scored = [
        candidate.model_copy(update={"score": score, "source": "rerank"})
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    top_k = state.get("top_k", settings.final_top_k)
    scored = scored[:top_k]
    for rank, candidate in enumerate(scored, start=1):
        candidate.rank = rank
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "reranked_candidates": scored,
        **_with_latency(state, "rerank", elapsed),
    }


async def child_dense_retrieve(state: RetrievalState) -> dict:
    """Retrieve child chunks with dense vector search."""
    settings = get_settings()
    ef_search = state.get("ef_search") or settings.ef_search_values[0]
    started = time.perf_counter()
    async with session_scope() as session:
        hits = await child_dense_search(
            session,
            state["query_embedding"],
            settings.dense_top_k,
            ef_search=ef_search,
        )
    elapsed = (time.perf_counter() - started) * 1000
    candidates = [
        Candidate(
            doc_id=hit["child_id"],
            title=hit["child_id"],
            content=hit["text"],
            score=hit["score"],
            source="dense",
            rank=rank,
        )
        for rank, hit in enumerate(hits, start=1)
    ]
    return {
        "child_dense_candidates": candidates,
        "child_metadata": {hit["child_id"]: hit for hit in hits},
        **_with_latency(state, "child_dense_retrieve", elapsed),
    }


async def child_sparse_retrieve(state: RetrievalState) -> dict:
    """Retrieve child chunks with PostgreSQL full-text search."""
    settings = get_settings()
    started = time.perf_counter()
    async with session_scope() as session:
        hits = await child_sparse_search(
            session, state["retrieval_query"], settings.sparse_top_k
        )
    elapsed = (time.perf_counter() - started) * 1000
    candidates = [
        Candidate(
            doc_id=hit["child_id"],
            title=hit["child_id"],
            content=hit["text"],
            score=hit["score"],
            source="sparse",
            rank=rank,
        )
        for rank, hit in enumerate(hits, start=1)
    ]
    return {
        "child_sparse_candidates": candidates,
        "child_metadata": {hit["child_id"]: hit for hit in hits},
        **_with_latency(state, "child_sparse_retrieve", elapsed),
    }


async def child_rrf_fuse(state: RetrievalState) -> dict:
    """Fuse child dense and sparse rankings."""
    settings = get_settings()
    started = time.perf_counter()
    fused = reciprocal_rank_fusion(
        [
            state.get("child_dense_candidates", []),
            state.get("child_sparse_candidates", []),
        ],
        k=settings.rrf_k,
    )[: settings.fused_top_k]
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "fused_children": fused,
        **_with_latency(state, "child_fusion", elapsed),
    }


async def child_rerank(state: RetrievalState) -> dict:
    """Rerank child chunks with the cross-encoder."""
    settings = get_settings()
    started = time.perf_counter()
    candidates = state.get("fused_children", [])
    pairs = [
        (state["retrieval_query"], candidate.content) for candidate in candidates
    ]
    scores = get_reranker_model().score_pairs(pairs)
    scored = [
        candidate.model_copy(update={"score": score, "source": "rerank"})
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    scored = scored[: settings.fused_top_k]
    for rank, candidate in enumerate(scored, start=1):
        candidate.rank = rank
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "reranked_children": scored,
        **_with_latency(state, "child_rerank", elapsed),
    }


async def parent_expand(state: RetrievalState) -> dict:
    """Expand reranked children into parent source documents."""
    settings = get_settings()
    started = time.perf_counter()
    metadata = state.get("child_metadata", {})
    reranked_children = state.get("reranked_children", [])
    reranked_ids = {child.doc_id for child in reranked_children}
    expansion_children = list(reranked_children)
    expansion_children.extend(
        child
        for child in state.get("fused_children", [])
        if child.doc_id not in reranked_ids
    )

    doc_scores: dict[str, float] = {}
    for child in expansion_children:
        child_meta = metadata.get(child.doc_id)
        if not child_meta:
            continue
        for doc_id in child_meta["source_doc_ids"]:
            if doc_id not in doc_scores or child.score > doc_scores[doc_id]:
                doc_scores[doc_id] = child.score

    top_k = state.get("top_k", settings.final_top_k)
    ordered_doc_ids = sorted(
        doc_scores, key=lambda doc_id: doc_scores[doc_id], reverse=True
    )[:top_k]
    async with session_scope() as session:
        documents = await get_documents_by_doc_ids(session, ordered_doc_ids)

    candidates = []
    for rank, doc_id in enumerate(ordered_doc_ids, start=1):
        document = documents.get(doc_id)
        if not document:
            continue
        candidates.append(
            Candidate(
                doc_id=doc_id,
                title=document["title"],
                content=document["content"],
                score=doc_scores[doc_id],
                source="rerank",
                rank=rank,
            )
        )

    elapsed = (time.perf_counter() - started) * 1000
    return {
        "reranked_candidates": candidates,
        **_with_latency(state, "parent_expand", elapsed),
    }


async def generate_answer(state: RetrievalState) -> dict:
    """Generate an answer with DeepSeek, falling back to extraction."""
    started = time.perf_counter()
    candidates = state.get("reranked_candidates", [])
    answer = await get_deepseek_generator().generate(state["query"], candidates)
    mode = "deepseek" if answer else "extractive"
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "llm_answer": answer or "",
        "generation_mode": mode,  # type: ignore[typeddict-item]
        **_with_latency(state, "llm_generate", elapsed),
    }


def _extractive_answer(query: str, candidates: list[Candidate]) -> str:
    """Build a concise answer using only retrieved document text."""
    terms = {
        term
        for term in re.findall(r"[a-z0-9$%]+", query.lower())
        if term not in _STOPWORDS and len(term) > 1
    }
    sentences: list[tuple[str, int]] = []
    for candidate in candidates[:2]:
        for sentence in re.split(r"(?<=[.!?])\s+", candidate.content):
            clean = sentence.strip()
            if not clean:
                continue
            lowered = clean.lower()
            score = sum(1 for term in terms if term in lowered)
            sentences.append((clean, score))

    sentences.sort(key=lambda item: item[1], reverse=True)
    chosen = [sentence for sentence, score in sentences[:2] if score > 0]
    if not chosen:
        chosen = [sentence for sentence, _ in sentences[:1]]
    answer = " ".join(chosen).strip()
    if len(answer) > 700:
        answer = answer[:697].rsplit(" ", maxsplit=1)[0] + "..."
    return answer or "No supporting evidence was found in the retrieved documents."


async def build_answer(state: RetrievalState) -> dict:
    """Build an extractive answer and evidence list."""
    started = time.perf_counter()
    candidates = state.get("reranked_candidates", [])
    llm_answer = state.get("llm_answer", "")
    generation_mode = state.get("generation_mode", "extractive")
    answer = llm_answer or _extractive_answer(state["query"], candidates)
    evidence = [
        Evidence(doc_id=candidate.doc_id, title=candidate.title, score=candidate.score)
        for candidate in candidates
    ]
    doc_ids = ", ".join(item.doc_id for item in evidence)
    if doc_ids and "Evidence:" not in answer:
        answer = f"{answer}\n\nEvidence: {doc_ids}."
    elapsed = (time.perf_counter() - started) * 1000
    latency = _with_latency(state, "answer", elapsed)["latency_ms"]
    latency["total"] = round(sum(latency.values()), 3)
    return {
        "answer": answer,
        "evidence": evidence,
        "generation_mode": generation_mode,
        "latency_ms": latency,
    }
