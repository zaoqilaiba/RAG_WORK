"""LangGraph ingestion workflow."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.ingestion.nodes import (
    build_parent_child_chunks_for_ingestion,
    create_indexes,
    embed_documents,
    load_documents,
    report_ingestion,
    upsert_documents,
    validate_documents,
)
from src.ingestion.schemas import IngestionState


def build_ingestion_graph():
    """Build and compile the ingestion workflow."""
    workflow = StateGraph(IngestionState)
    workflow.add_node("load", load_documents)
    workflow.add_node("validate", validate_documents)
    workflow.add_node("embed", embed_documents)
    workflow.add_node("upsert", upsert_documents)
    workflow.add_node("build_parent_child", build_parent_child_chunks_for_ingestion)
    workflow.add_node("create_index", create_indexes)
    workflow.add_node("report", report_ingestion)

    workflow.set_entry_point("load")
    workflow.add_edge("load", "validate")
    workflow.add_edge("validate", "embed")
    workflow.add_edge("embed", "upsert")
    workflow.add_edge("upsert", "build_parent_child")
    workflow.add_edge("build_parent_child", "create_index")
    workflow.add_edge("create_index", "report")
    workflow.add_edge("report", END)
    return workflow.compile()


INGESTION_GRAPH = build_ingestion_graph()


async def run_ingestion(source_path: str) -> dict:
    """Execute the ingestion workflow."""
    return await INGESTION_GRAPH.ainvoke({"source_path": source_path, "errors": []})
