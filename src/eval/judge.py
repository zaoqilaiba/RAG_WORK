"""LLM-as-a-Judge evaluation for context relevance and faithfulness."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.config import get_settings
from src.models.llm import get_deepseek_generator

logger = logging.getLogger(__name__)

_JUDGE_PROMPT = """You are an evaluation judge for a retrieval-augmented answering system.
Score the following case on two dimensions, each as an integer from 0 to 5:

1. context_relevance: How relevant are the retrieved evidence documents to the question?
   5 = directly answer the question with all needed facts; 0 = completely irrelevant.
2. faithfulness: Are all factual claims in the answer supported by the evidence?
   5 = fully supported with no hallucination; 0 = mostly fabricated.

Question:
{query}

Retrieved evidence documents:
{contexts}

Generated answer:
{answer}

Respond with ONLY a JSON object in this exact form:
{{"context_relevance": <int 0-5>, "faithfulness": <int 0-5>}}"""


def _parse_scores(content: str) -> dict[str, float] | None:
    """Parse the judge JSON reply, tolerating surrounding prose or code fences."""
    match = re.search(r"\{[^{}]*\}", content, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        relevance = float(parsed["context_relevance"])
        faithfulness = float(parsed["faithfulness"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return {
        "context_relevance": min(5.0, max(0.0, relevance)) / 5.0,
        "faithfulness": min(5.0, max(0.0, faithfulness)) / 5.0,
    }


async def judge_case(
    query: str,
    contexts: list[str],
    answer: str,
) -> dict[str, float] | None:
    """Judge one query/context/answer case; return None when unavailable."""
    generator = get_deepseek_generator()
    if generator.client is None:
        return None

    settings = get_settings()
    context_text = "\n\n".join(contexts) or "(no evidence retrieved)"
    prompt = _JUDGE_PROMPT.format(
        query=query,
        contexts=context_text[:6000],
        answer=answer[:3000],
    )
    try:
        response = await generator.client.chat.completions.create(
            model=settings.deepseek_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=64,
            timeout=settings.deepseek_timeout_seconds,
        )
        content = response.choices[0].message.content or ""
        return _parse_scores(content)
    except Exception as exc:
        logger.warning("LLM-as-a-Judge call failed: %s", exc)
        return None


async def run_llm_judge(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate judge scores over all cases.

    Each case must contain ``query``, ``contexts`` and ``answer``.
    Scores are normalised to 0-1. Returns an empty dict when no case was judged.
    """
    scores: list[dict[str, float]] = []
    for case in cases:
        result = await judge_case(
            case["query"],
            case.get("contexts", []),
            case.get("answer", ""),
        )
        if result is not None:
            scores.append(result)

    if not scores:
        return {}

    count = len(scores)
    return {
        "judged_cases": count,
        "context_relevance": round(
            sum(item["context_relevance"] for item in scores) / count, 4
        ),
        "faithfulness": round(
            sum(item["faithfulness"] for item in scores) / count, 4
        ),
        "score_scale": "0-1 (raw 0-5 divided by 5)",
        "judge_model": get_settings().deepseek_model,
    }
