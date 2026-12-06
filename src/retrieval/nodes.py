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
    """Convert repository rows into Candidate models.

    辅助函数（非节点）：把 repository 返回的原始 dict 列表转成强类型 Candidate，
    供 RRF 融合、重排等后续节点统一处理。
    """
    return [Candidate.model_validate(row) for row in raw]


def _with_latency(state: RetrievalState, key: str, value: float) -> dict:
    """Return a state patch that preserves all latency measurements.

    辅助函数（非节点）：向 latency_ms 里累加某一阶段的耗时（毫秒，保留 3 位）。
    - 用 dict(state...) 复制后追加，避免直接改原 state（LangGraph 要求节点返回补丁）。
    - 每个耗时节点都用它，最终 build_answer 把各阶段耗时求和得到 total。
    """
    latency = dict(state.get("latency_ms", {}))
    latency[key] = round(value, 3)
    return {"latency_ms": latency}


def _dynamic_rerank_topk(scores: list[float], settings: Any) -> tuple[int, dict[str, Any]]:
    """Select top-k by relative or absolute score cliff.

    Scores are expected to be Sigmoid-normalized into [0, 1]. Scan boundaries from
    RERANK_MIN_TOPK to RERANK_MAX_TOPK; keep the rank count where either the absolute
    gap or the relative drop crosses its threshold. If no cliff is found, keep the
    configured maximum.
    """
    total = len(scores)
    if total == 0:
        return 0, {"triggered": False, "cut_rank": 0, "gap_abs": 0.0, "gap_ratio": 0.0}

    upper = min(settings.rerank_max_topk, total)
    lower = min(settings.rerank_min_topk, upper)
    for keep in range(lower, upper):
        previous = scores[keep - 1]
        current = scores[keep]
        gap_abs = max(0.0, previous - current)
        gap_ratio = gap_abs / previous if previous > 1e-6 else 0.0
        if (
            gap_abs >= settings.rerank_gap_abs
            or gap_ratio >= settings.rerank_gap_ratio
        ):
            return keep, {
                "triggered": True,
                "cut_rank": keep,
                "gap_abs": round(gap_abs, 6),
                "gap_ratio": round(gap_ratio, 6),
            }

    return upper, {
        "triggered": False,
        "cut_rank": 0,
        "gap_abs": 0.0,
        "gap_ratio": 0.0,
    }


async def translate_query(state: RetrievalState) -> dict:
    """Translate a CJK query into English for retrieval.

    检索节点 1：查询翻译（translate_query）
    - 职责：知识库是英文，若用户用中文提问，先调 DeepSeek 翻成英文再检索。
            非中文或翻译失败时，直接用原查询（保证流程不中断）。
    - 输入：state["query"]。
    - 输出：{"retrieval_query": 英文或原句, "latency_ms.query_translation": 耗时}。
    """
    started = time.perf_counter()
    # translate() 内部判断是否含中文；无需翻译或失败返回 None。
    translated = await get_deepseek_generator().translate(state["query"])
    # 有翻译结果用翻译，否则回退原查询。
    retrieval_query = translated or state["query"]
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "retrieval_query": retrieval_query,
        **_with_latency(state, "query_translation", elapsed),
    }


async def embed_query(state: RetrievalState) -> dict:
    """Embed the query with the local dense model.

    检索节点 2：查询向量化（embed_query）
    - 职责：用与入库相同（必须相同！）的 BGE 模型把查询编码成 1024 维向量，
            供后续稠密检索使用。
    - 输入：state["retrieval_query"]（翻译后的查询）。
    - 输出：{"query_embedding": [...1024], "latency_ms.embedding": 耗时}。
    """
    started = time.perf_counter()
    # encode 返回批量结果，取第 0 个即为该查询的向量。
    vector = get_embedding_model().encode([state["retrieval_query"]])[0]
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "query_embedding": vector,
        **_with_latency(state, "embedding", elapsed),
    }


async def dense_retrieve(state: RetrievalState) -> dict:
    """Retrieve dense candidates from pgvector.

    【整文档版】稠密检索（dense_retrieve）
    - 用途：在 documents 主表上做 pgvector 向量检索，主要用于评测 baseline。
      （主链路用的是下面的 child_dense_retrieve 子块版。）
    - 输入：state["query_embedding"]、可选的 ef_search。
    - 输出：{"dense_candidates": [Candidate...], "latency_ms.dense_retrieve": 耗时}。
    """
    settings = get_settings()
    # 查询时 HNSW 的搜索宽度：优先用请求指定的，否则取配置里的第一个。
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
    """Retrieve sparse candidates from PostgreSQL full-text search.

    【整文档版】稀疏检索（sparse_retrieve）
    - 用途：在 documents 主表上用 tsvector 全文检索（ts_rank 打分），主要供评测。
    - 输入：state["query"]（原始查询，整文档版不做翻译规范化）。
    - 输出：{"sparse_candidates": [Candidate...], "latency_ms.sparse_retrieve": 耗时}。
    """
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
    """Fuse dense and sparse rankings using RRF.

    【整文档版】RRF 融合（rrf_fuse）
    - 用途：把稠密、稀疏两路整文档结果用倒数排名融合（Reciprocal Rank Fusion）。
    - 输入：state["dense_candidates"] + state["sparse_candidates"]。
    - 输出：{"fused_candidates": 前 fused_top_k 条, "latency_ms.fusion": 耗时}。
    """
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
    """Rerank fused candidates with the local cross-encoder.

    【整文档版】重排序（rerank）
    - 用途：用 BGE-Reranker（Cross-Encoder）对融合后的整文档候选逐对打分重排。
    - 输入：state["fused_candidates"]。
    - 输出：{"reranked_candidates": 前 top_k 条, "latency_ms.rerank": 耗时}。
    """
    settings = get_settings()
    started = time.perf_counter()
    candidates = state.get("fused_candidates", [])
    # 构造 (查询, 文档全文) 打分对，用标题+正文作为文档表示。
    pairs = [
        (state["query"], f"{candidate.title}\n{candidate.content}")
        for candidate in candidates
    ]
    # Cross-Encoder 直接输出相关性分数（越高越相关）。
    scores = get_reranker_model().score_pairs(pairs)
    # 把分数写回候选，并标记来源为 rerank。
    scored = [
        candidate.model_copy(update={"score": score, "source": "rerank"})
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    # 截断到最终 top_k，并重新编号 rank。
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
    """Retrieve child chunks with dense vector search.

    检索节点 3a：子块稠密检索（child_dense_retrieve）—— 主链路第一路
    - 职责：在 chunk_children（子块表）上做 pgvector 向量检索，取 top dense_top_k（默认50）。
            此时 doc_id 字段装的是 child_id，后面 parent_expand 再还原成原文档。
    - 输入：state["query_embedding"]、可选 ef_search。
    - 输出：child_dense_candidates（子块候选）+ child_metadata（child_id→原始命中行）。
    """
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
    # 把命中行包装成 Candidate；此处 doc_id 暂存 child_id。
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
        # 保存完整命中信息（含 parent_id、source_doc_ids），供 parent_expand 使用。
        "child_metadata": {hit["child_id"]: hit for hit in hits},
        **_with_latency(state, "child_dense_retrieve", elapsed),
    }


async def child_sparse_retrieve(state: RetrievalState) -> dict:
    """Retrieve child chunks with PostgreSQL full-text search.

    检索节点 3b：子块稀疏检索（child_sparse_retrieve）—— 主链路第二路
    - 职责：在 chunk_children 上用 tsvector 全文检索（OR 语义，ts_rank 打分），
            取 top sparse_top_k（默认50）。与稠密检索并行执行。
    - 输入：state["retrieval_query"]（翻译后的查询）。
    - 输出：child_sparse_candidates + child_metadata（与稠密路合并）。
    """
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
        # 注意：LangGraph 会把两路的 child_metadata 按 key 合并（dict 浅合并）。
        "child_metadata": {hit["child_id"]: hit for hit in hits},
        **_with_latency(state, "child_sparse_retrieve", elapsed),
    }


async def child_rrf_fuse(state: RetrievalState) -> dict:
    """Fuse child dense and sparse rankings.

    检索节点 4：子块 RRF 融合（child_rrf_fuse）
    - 职责：把子块的两路结果（稠密 + 稀疏）用 RRF 合并成一个排序，
            取前 fused_top_k（默认30）条进入重排。
    - 输入：child_dense_candidates + child_sparse_candidates。
    - 输出：{"fused_children": 前30条, "latency_ms.child_fusion": 耗时}。
    """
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
    """Rerank child chunks with the cross-encoder.

    检索节点 5：子块重排序（child_rerank）
    - 职责：用 BGE-Reranker（Cross-Encoder）对融合后的子块逐对打分
            (查询, 子块文本)，按分数降序重排，取前 fused_top_k 条。
    - 输入：state["fused_children"]。
    - 输出：{"reranked_children": 重排后子块, "latency_ms.child_rerank": 耗时}。
    """
    settings = get_settings()
    started = time.perf_counter()
    candidates = state.get("fused_children", [])
    # Cross-Encoder 需要「查询 + 单条文本」一起输入，才能捕捉细粒度相关性。
    pairs = [
        (state["retrieval_query"], candidate.content) for candidate in candidates
    ]
    scores = get_reranker_model().score_pairs(pairs)
    # 写回分数并标记来源为 rerank。
    scored = [
        candidate.model_copy(update={"score": score, "source": "rerank"})
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    if state.get("truncate", True):
        # 上线服务策略：按分数断崖动态截断，少而准。
        dynamic_topk, dynamic_gap = _dynamic_rerank_topk(
            [candidate.score for candidate in scored], settings
        )
        scored = scored[:dynamic_topk]
    else:
        # 评测模式：保留完整重排排序，使 @K 在两套系统间同一预算可比。
        dynamic_topk = len(scored)
        dynamic_gap = {"triggered": False, "cut_rank": 0, "gap_abs": 0.0, "gap_ratio": 0.0}
    for rank, candidate in enumerate(scored, start=1):
        candidate.rank = rank
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "reranked_children": scored,
        "rerank_topk": dynamic_topk,
        "rerank_gap": dynamic_gap,
        **_with_latency(state, "child_rerank", elapsed),
    }


async def parent_expand(state: RetrievalState) -> dict:
    """Expand reranked children into parent source documents.

    检索节点 6：父级还原（parent_expand）—— parent-child 策略的「小检索大」
    - 职责：把动态 top-k 后的重排子块映射回它所属的原始 doc_id，使最终证据是「完整原文」
            而不是零碎子块。做法：
              1) 只使用动态 top-k 截断后的重排子块作为候选；
              2) 每个子块按其 source_doc_ids 给原始文档打分（取该文档命中的最高子块分）；
              3) 按分数排序取 top_k 个 doc_id，回 documents 表取完整正文。
    - 输入：state["reranked_children"]、state["child_metadata"]。
    - 输出：{"reranked_candidates": 原始文档级候选, "latency_ms.parent_expand": 耗时}。
    """
    settings = get_settings()
    started = time.perf_counter()
    metadata = state.get("child_metadata", {})
    # 动态 top-k 截断后的重排子块直接作为父级展开候选，避免断崖后候选被补回。
    expansion_children = list(state.get("reranked_children", []))

    # doc_scores：原始 doc_id -> 该文档的最好分数（由命中它的子块得分决定）。
    doc_scores: dict[str, float] = {}
    for child in expansion_children:
        child_meta = metadata.get(child.doc_id)
        if not child_meta:
            continue
        # 一个子块可能来自多篇原始文档，逐篇以其得分参与比较。
        for doc_id in child_meta["source_doc_ids"]:
            if doc_id not in doc_scores or child.score > doc_scores[doc_id]:
                doc_scores[doc_id] = child.score

    # 按文档分数排序，取最终 top_k（默认10）篇原始文档。
    top_k = state.get("top_k", settings.final_top_k)
    ordered_doc_ids = sorted(
        doc_scores, key=lambda doc_id: doc_scores[doc_id], reverse=True
    )[:top_k]
    # 回主表查这些 doc_id 的完整标题和正文。
    async with session_scope() as session:
        documents = await get_documents_by_doc_ids(session, ordered_doc_ids)

    # 组装成文档级候选（此时 doc_id 恢复为真正的原始文档 ID）。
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
    """Generate an answer with DeepSeek, falling back to extraction.

    检索节点 7：生成（generate_answer，即 README 里的 "DeepSeek generation"）
    - 职责：把查询 + 父级证据交给 DeepSeek 生成回答。若没有 API Key / 超时 / 报错，
            则返回 None，并把模式标记为 extractive（真正回退在下一步 build_answer）。
    - 输入：state["query"]、state["reranked_candidates"]。
    - 输出：{"llm_answer": 文本或"", "generation_mode": "deepseek"|"extractive"}。
    """
    started = time.perf_counter()
    candidates = state.get("reranked_candidates", [])
    # generate() 内部处理异常，失败时返回 None。
    answer = await get_deepseek_generator().generate(state["query"], candidates)
    # 有回答=deepseek 模式；None=extractive（稍后由 build_answer 抽取式补全）。
    mode = "deepseek" if answer else "extractive"
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "llm_answer": answer or "",
        "generation_mode": mode,  # type: ignore[typeddict-item]
        **_with_latency(state, "llm_generate", elapsed),
    }


def _extractive_answer(query: str, candidates: list[Candidate]) -> str:
    """Build a concise answer using only retrieved document text.

    辅助函数（回退生成）：当 DeepSeek 不可用时，从检索到的文档里抽取式作答。
    - 做法：抽取查询关键词，给前 2 篇文档的每个句子按「命中关键词数」打分，
            取分数最高的 1~2 句拼成答案，超过 700 字则截断。
    - 好处：无需外部 API，保证系统始终能返回有出处依据的答案。
    """
    # 提取查询里的有效词（去掉停用词和单字符），用于句子打分。
    terms = {
        term
        for term in re.findall(r"[a-z0-9$%]+", query.lower())
        if term not in _STOPWORDS and len(term) > 1
    }
    # 收集 (句子, 命中关键词数) 打分对，只看前 2 篇候选。
    sentences: list[tuple[str, int]] = []
    for candidate in candidates[:2]:
        for sentence in re.split(r"(?<=[.!?])\s+", candidate.content):
            clean = sentence.strip()
            if not clean:
                continue
            lowered = clean.lower()
            score = sum(1 for term in terms if term in lowered)
            sentences.append((clean, score))

    # 按命中数排序，优先选得分>0 的句子。
    sentences.sort(key=lambda item: item[1], reverse=True)
    chosen = [sentence for sentence, score in sentences[:2] if score > 0]
    # 若没有命中关键词的句子，退而取第一句兜底。
    if not chosen:
        chosen = [sentence for sentence, _ in sentences[:1]]
    answer = " ".join(chosen).strip()
    # 控制长度，避免过长。
    if len(answer) > 700:
        answer = answer[:697].rsplit(" ", maxsplit=1)[0] + "..."
    return answer or "No supporting evidence was found in the retrieved documents."


async def build_answer(state: RetrievalState) -> dict:
    """Build an extractive answer and evidence list.

    检索节点 8：组装（build_answer，终点）
    - 职责：决定最终答案并打包完整输出：
              1) 选答案：DeepSeek 有结果就用，否则走 _extractive_answer 回退；
              2) 组装 evidence 列表（doc_id/title/score）；
              3) 在答案尾部追加 Evidence: doc_id 列表（若尚未包含）；
              4) 汇总各阶段耗时得到 total 总延迟。
    - 输入：state["llm_answer"]、state["reranked_candidates"]、state["latency_ms"]。
    - 输出：API 直接返回的字段 answer / evidence / generation_mode / latency_ms。
    """
    started = time.perf_counter()
    candidates = state.get("reranked_candidates", [])
    llm_answer = state.get("llm_answer", "")
    generation_mode = state.get("generation_mode", "extractive")
    # 关键二选一：LLM 回答优先，否则抽取式回退。
    answer = llm_answer or _extractive_answer(state["query"], candidates)
    # 把文档级候选转成精简的 evidence 结构（含来源 doc_id、标题、分数）。
    evidence = [
        Evidence(doc_id=candidate.doc_id, title=candidate.title, score=candidate.score)
        for candidate in candidates
    ]
    # 在答案末尾附上证据 doc_id 列表，方便坐席追溯来源、便于评测对齐。
    doc_ids = ", ".join(item.doc_id for item in evidence)
    if doc_ids and "Evidence:" not in answer:
        answer = f"{answer}\n\nEvidence: {doc_ids}."
    elapsed = (time.perf_counter() - started) * 1000
    # 记录本阶段耗时，并汇总前面所有阶段耗时得到 total。
    latency = _with_latency(state, "answer", elapsed)["latency_ms"]
    latency["total"] = round(sum(latency.values()), 3)
    return {
        "answer": answer,
        "evidence": evidence,
        "generation_mode": generation_mode,
        "latency_ms": latency,
    }
