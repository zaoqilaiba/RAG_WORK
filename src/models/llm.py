"""DeepSeek answer generation client."""

from __future__ import annotations

import logging
import re
from functools import lru_cache

from openai import AsyncOpenAI

from src.config import Settings, get_settings
from src.retrieval.schemas import Candidate

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_TRANSLATION_PROMPT = (
    "Translate the following query into English for retrieval over an English "
    "knowledge base. Output only the translated query, with no explanation."
)


def needs_translation(query: str) -> bool:
    """Return True when the query contains CJK characters."""
    return bool(_CJK_RE.search(query))


_SYSTEM_PROMPT = (
    "You are a credit-card support answer assistant. "
    "Answer only from the provided evidence. "
    "Do not invent numbers, policies, or products. "
    "Structure your answer as follows: "
    "1. Start with a one-sentence DIRECT ANSWER that summarizes the key conclusion. "
    "2. Then give supporting DETAILS as short bullet points grouped by topic or product, "
    "not by evidence document. Include the exact figures and conditions. "
    "3. Cite the relevant document IDs inline, e.g. (DOC-0039). "
    "If the evidence is insufficient, state what is missing explicitly. "
    "Do not merely restate or quote the evidence documents one by one. "
    "Always respond in two clearly labeled sections: "
    "first 'Original:' with the answer in the original language of the evidence "
    "(usually English), then '中文翻译:' with an accurate Chinese translation."
)


def build_answer_prompt(query: str, candidates: list[Candidate]) -> str:
    """Build a grounded prompt from the query and reranked candidates."""
    evidence_blocks = []
    for candidate in candidates[:5]:
        content = candidate.content[:1400].replace("\n", " ")
        evidence_blocks.append(
            f"[{candidate.doc_id}] {candidate.title}\n{content}"
        )
    evidence = "\n\n".join(evidence_blocks) or "No evidence provided."
    return (
        f"User question:\n{query}\n\n"
        f"Evidence documents:\n{evidence}\n\n"
        "Answer the question with a synthesis of the evidence above: "
        "lead with a direct one-sentence conclusion, then list the key details "
        "as concise bullets grouped by topic or product, each with document IDs. "
        "Do not reproduce the evidence documents paragraph by paragraph. "
        "If the evidence is insufficient, say so explicitly. "
        "Give the original answer first, then the Chinese translation, "
        "each under its own label as instructed."
    )


class DeepSeekAnswerGenerator:
    """Generate answers through the OpenAI-compatible DeepSeek API."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize the DeepSeek client when an API key is configured."""
        self.settings = settings or get_settings()
        self.enabled = (
            self.settings.use_deepseek_answer
            and bool(self.settings.deepseek_api_key)
        )
        self.client: AsyncOpenAI | None = None
        if self.settings.deepseek_api_key:
            self.client = AsyncOpenAI(
                api_key=self.settings.deepseek_api_key,
                base_url=self.settings.deepseek_base_url,
            )
        self.enabled = self.enabled and self.client is not None

    async def translate(self, query: str) -> str | None:
        """Translate a CJK query into English; return None when unnecessary."""
        if not needs_translation(query) or self.client is None:
            return None
        try:
            response = await self.client.chat.completions.create(
                model=self.settings.deepseek_model,
                messages=[
                    {"role": "system", "content": _TRANSLATION_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0,
                max_tokens=128,
                timeout=self.settings.deepseek_timeout_seconds,
            )
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception as exc:
            logger.warning("Query translation failed; using original query: %s", exc)
            return None

    async def generate(self, query: str, candidates: list[Candidate]) -> str | None:
        """Generate a grounded answer, or return None to trigger fallback."""
        if not self.enabled or self.client is None:
            return None

        try:
            response = await self.client.chat.completions.create(
                model=self.settings.deepseek_model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_answer_prompt(query, candidates),
                    },
                ],
                temperature=self.settings.deepseek_temperature,
                max_tokens=self.settings.deepseek_max_tokens,
                timeout=self.settings.deepseek_timeout_seconds,
            )
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception as exc:
            logger.warning("DeepSeek generation failed; using extractive answer: %s", exc)
            return None


@lru_cache(maxsize=1)
def get_deepseek_generator() -> DeepSeekAnswerGenerator:
    """Return a cached DeepSeek answer generator."""
    return DeepSeekAnswerGenerator()
