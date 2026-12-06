"""Command-line entry point for the RAG system."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys

import uvicorn

from src.config import get_settings
from src.db.base import init_db, session_scope
from src.db.repository import ensure_indexes
from src.eval.runner import run_evaluation, run_retrieval_evaluation
from src.ingestion.graph import run_ingestion


def _setup() -> None:
    """Install project dependencies into the current Python interpreter."""
    subprocess.check_call(["uv", "pip", "install", "--python", sys.executable, "."])
    subprocess.check_call(["uv", "lock"])


def _compose(args: list[str]) -> None:
    """Run docker compose with the given arguments."""
    subprocess.check_call(["docker", "compose", *args])


async def _ingest() -> None:
    """Initialize schema and ingest documents."""
    settings = get_settings()
    await init_db()
    result = await run_ingestion(str(settings.kb_documents_file))
    print(f"Ingestion stats: {result.get('stats')}")


async def _index() -> None:
    """Initialize schema and create indexes."""
    settings = get_settings()
    await init_db()
    async with session_scope() as session:
        await ensure_indexes(session, settings)
    print("Indexes ready")


async def _eval() -> None:
    """Run the full evaluation suite."""
    data = await run_evaluation()
    print(f"Evaluation complete: {data['query_count']} queries")


async def _eval_retrieval() -> None:
    """Run retrieval-only evaluation suite."""
    data = await run_retrieval_evaluation()
    dynamic = data.get("rerank_dynamic_topk", {})
    print(f"Retrieval evaluation complete: {data['query_count']} queries")
    print(
        "Dynamic top-k: "
        f"avg={dynamic.get('avg_topk', 0.0)}, "
        f"cliff_queries={dynamic.get('cliff_triggered', 0)}"
    )


def _api() -> None:
    """Start the FastAPI application."""
    uvicorn.run("src.api.app:app", host="127.0.0.1", port=8000, reload=False)


async def _all_workflow() -> None:
    """Run ingestion and evaluation in a single event loop."""
    await _ingest()
    await _eval()


def _all() -> None:
    """Run database, ingestion and evaluation."""
    _compose(["up", "-d", "postgres"])
    asyncio.run(_all_workflow())


def main() -> None:
    """Parse and dispatch CLI commands."""
    parser = argparse.ArgumentParser(description="RAG system CLI")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=[
            "setup",
            "db-up",
            "db-down",
            "ingest",
            "index",
            "eval",
            "eval-retrieval",
            "api",
            "all",
        ],
    )
    args = parser.parse_args()

    commands = {
        "setup": _setup,
        "db-up": lambda: _compose(["up", "-d", "postgres"]),
        "db-down": lambda: _compose(["down"]),
        "ingest": lambda: asyncio.run(_ingest()),
        "index": lambda: asyncio.run(_index()),
        "eval": lambda: asyncio.run(_eval()),
        "eval-retrieval": lambda: asyncio.run(_eval_retrieval()),
        "api": _api,
        "all": _all,
    }
    commands[args.command]()


if __name__ == "__main__":
    main()
