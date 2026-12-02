"""FastAPI application for the retrieval workflow."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import LatencyBreakdown, SearchRequest, SearchResponse
from src.errors import RAGError
from src.retrieval.graph import run_retrieval

app = FastAPI(
    title="Apex RAG Search API",
    version="1.0.0",
    description="Hybrid search and reranking API for the credit-card support copilot.",
)

WEB_DIR = Path(__file__).parent / "web"


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/api/v1/search", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    """Run the LangGraph retrieval workflow for a query."""
    try:
        result = await run_retrieval(request.query, top_k=request.top_k)
    except RAGError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    detail = dict(result.get("latency_ms", {}))
    retrieval = sum(
        detail.get(key, 0.0)
        for key in (
            "child_dense_retrieve",
            "child_sparse_retrieve",
            "child_fusion",
            "parent_expand",
        )
    )
    rerank = detail.get("child_rerank", 0.0)
    generation = detail.get("query_translation", 0.0) + detail.get("llm_generate", 0.0)
    latency = LatencyBreakdown(
        retrieval=round(retrieval, 3),
        rerank=rerank,
        generation=generation,
        total=detail.get(
            "total",
            round(retrieval + rerank + generation, 3),
        ),
        detail=detail,
    )
    return SearchResponse(
        answer=result.get("answer", ""),
        evidence=result.get("evidence", []),
        generation_mode=result.get("generation_mode", "extractive"),
        latency_ms=latency,
    )


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the single-page web UI."""
    return FileResponse(WEB_DIR / "index.html")


app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")
