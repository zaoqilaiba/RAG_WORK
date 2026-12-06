"""LangGraph retrieval workflow."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.config import get_settings
from src.retrieval.nodes import (
    build_answer,
    child_dense_retrieve,
    child_rerank,
    child_rrf_fuse,
    child_sparse_retrieve,
    embed_query,
    generate_answer,
    parent_expand,
    translate_query,
)
from src.retrieval.schemas import RetrievalState


def build_retrieval_graph():
    """Build and compile the retrieval workflow."""
    workflow = StateGraph(RetrievalState)
    workflow.add_node("translate_query", translate_query)
    workflow.add_node("embed_query", embed_query)
    workflow.add_node("child_dense_retrieve", child_dense_retrieve)
    workflow.add_node("child_sparse_retrieve", child_sparse_retrieve)
    workflow.add_node("child_rrf_fuse", child_rrf_fuse)
    workflow.add_node("child_rerank", child_rerank)
    workflow.add_node("parent_expand", parent_expand)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("build_answer", build_answer)

    workflow.set_entry_point("translate_query")
    workflow.add_edge("translate_query", "embed_query")
    workflow.add_edge("embed_query", "child_dense_retrieve")
    workflow.add_edge("embed_query", "child_sparse_retrieve")
    workflow.add_edge("child_dense_retrieve", "child_rrf_fuse")
    workflow.add_edge("child_sparse_retrieve", "child_rrf_fuse")
    workflow.add_edge("child_rrf_fuse", "child_rerank")
    workflow.add_edge("child_rerank", "parent_expand")
    workflow.add_edge("parent_expand", "generate_answer")
    workflow.add_edge("generate_answer", "build_answer")
    workflow.add_edge("build_answer", END)
    return workflow.compile()


RETRIEVAL_GRAPH = build_retrieval_graph()


def build_retrieval_only_graph():
    """Build a retrieval-only workflow with no translate/generate nodes."""
    workflow = StateGraph(RetrievalState)
    workflow.add_node("embed_query", embed_query)
    workflow.add_node("child_dense_retrieve", child_dense_retrieve)
    workflow.add_node("child_sparse_retrieve", child_sparse_retrieve)
    workflow.add_node("child_rrf_fuse", child_rrf_fuse)
    workflow.add_node("child_rerank", child_rerank)
    workflow.add_node("parent_expand", parent_expand)

    workflow.set_entry_point("embed_query")
    workflow.add_edge("embed_query", "child_dense_retrieve")
    workflow.add_edge("embed_query", "child_sparse_retrieve")
    workflow.add_edge("child_dense_retrieve", "child_rrf_fuse")
    workflow.add_edge("child_sparse_retrieve", "child_rrf_fuse")
    workflow.add_edge("child_rrf_fuse", "child_rerank")
    workflow.add_edge("child_rerank", "parent_expand")
    workflow.add_edge("parent_expand", END)
    return workflow.compile()


RETRIEVAL_ONLY_GRAPH = build_retrieval_only_graph()


async def run_retrieval(
    query: str,
    top_k: int | None = None,
    ef_search: int | None = None,
) -> dict:
    """Execute the enhanced retrieval workflow."""
    settings = get_settings()
    effective_top_k = min(top_k or settings.final_top_k, settings.final_top_k)
    return await RETRIEVAL_GRAPH.ainvoke(
        {
            "query": query,
            "top_k": effective_top_k,
            "ef_search": ef_search,
            "errors": [],
            "latency_ms": {},
        }
    )


async def run_retrieval_only(
    query: str,
    top_k: int | None = None,
    ef_search: int | None = None,
    truncate: bool = True,
) -> dict:
    """Execute retrieval-only workflow without translation or answer generation.

    truncate=True  : 应用动态断崖截断（上线服务策略，用于演示/API）。
    truncate=False : 保留完整重排排序（评测用），使 @K 指标在相同预算下可比。
    """
    settings = get_settings()
    effective_top_k = min(top_k or settings.final_top_k, settings.final_top_k)
    return await RETRIEVAL_ONLY_GRAPH.ainvoke(
        {
            "query": query,
            "retrieval_query": query,
            "top_k": effective_top_k,
            "ef_search": ef_search,
            "truncate": truncate,
            "errors": [],
            "latency_ms": {},
        }
    )
