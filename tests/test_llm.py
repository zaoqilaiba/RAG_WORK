"""DeepSeek prompt tests."""

from src.models.llm import build_answer_prompt
from src.retrieval.schemas import Candidate


def test_prompt_contains_query_and_evidence_ids() -> None:
    """Grounding prompt must include the query and evidence document IDs."""
    candidate = Candidate(
        doc_id="DOC-0003",
        title="Everyday Freedom Terms",
        content="The balance transfer fee is 3% or $5 minimum.",
        score=0.9,
        source="rerank",
        rank=1,
    )
    prompt = build_answer_prompt("What is the balance transfer fee?", [candidate])
    assert "What is the balance transfer fee?" in prompt
    assert "DOC-0003" in prompt
    assert "3% or $5 minimum" in prompt
    assert "only the evidence" in prompt
