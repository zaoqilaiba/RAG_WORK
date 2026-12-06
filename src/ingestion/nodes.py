"""Nodes for the LangGraph ingestion workflow."""

from __future__ import annotations

import json
from pathlib import Path

from src.db.base import session_scope
from src.db.repository import (
    count_documents,
    ensure_indexes,
    upsert_chunk_children,
    upsert_chunk_parents,
)
from src.db.repository import (
    upsert_documents as repo_upsert_documents,
)
from src.errors import DatasetLoadError, ValidationError
from src.eval.chunking import build_parent_child_chunks
from src.ingestion.schemas import IngestionState, KnowledgeDocument
from src.models.embedding import get_embedding_model


async def load_documents(state: IngestionState) -> dict:
    """Load raw JSON documents from the configured source path.

    节点 1：加载（load）
    - 职责：从 state["source_path"] 指定的 JSON 文件读取原始知识库数组。
    - 输入：state["source_path"]（例如 data/kb_documents.json）。
    - 输出：{"raw_documents": [...]}，即尚未校验的原始字典列表。
    - 异常：文件读不到 / 解析失败 / 根节点不是数组，统一抛 DatasetLoadError。
    """
    # 把字符串路径转成 Path 对象，方便后续 open。
    path = Path(state["source_path"])
    try:
        # 以 UTF-8 读取整个 JSON 文件到内存（数据集只有 150 条，量小无压力）。
        with path.open("r", encoding="utf-8") as handle:
            documents = json.load(handle)
    except Exception as exc:
        # 任何读取/解析异常都包装成项目自定义异常，附带路径便于定位。
        msg = f"Failed to load dataset from {path}: {exc}"
        raise DatasetLoadError(msg) from exc

    # 数据集根节点必须是 JSON 数组，否则说明数据格式不对。
    if not isinstance(documents, list):
        msg = "Dataset root must be a JSON array"
        raise DatasetLoadError(msg)
    # 返回给下一个节点（validate）使用。
    return {"raw_documents": documents}


async def validate_documents(state: IngestionState) -> dict:
    """Validate documents and reject duplicate doc IDs.

    节点 2：校验（validate）
    - 职责：用 Pydantic 模型 KnowledgeDocument 逐条校验原始字典的字段/类型，
            同时检测重复的 doc_id（重复直接报错，避免入库串数据）。
    - 输入：state["raw_documents"]（load 节点的输出）。
    - 输出：{"validated_documents": [KnowledgeDocument, ...]}，强类型对象列表。
    - 异常：字段缺失/类型不符 → ValidationError；doc_id 重复 → ValidationError。
    """
    validated: list[KnowledgeDocument] = []
    # seen 用于记录已出现过的 doc_id，实现去重检测。
    seen: set[str] = set()
    # start=1 让 index 从 1 开始，报错时更符合人类阅读习惯（第几条）。
    for index, raw in enumerate(state.get("raw_documents", []), start=1):
        try:
            # 逐条把原始 dict 转成强类型模型，字段类型错误会在这里暴露。
            document = KnowledgeDocument.model_validate(raw)
        except Exception as exc:
            # 明确指出是哪一条（index）出错，方便修数据。
            msg = f"Invalid document at index {index}: {exc}"
            raise ValidationError(msg) from exc
        # 同一 doc_id 第二次出现即视为数据错误（主键会冲突）。
        if document.doc_id in seen:
            msg = f"Duplicate doc_id detected: {document.doc_id}"
            raise ValidationError(msg)
        seen.add(document.doc_id)
        validated.append(document)
    # 返回校验后的强类型列表，供 embed 节点使用。
    return {"validated_documents": validated}


def _document_text(document: KnowledgeDocument) -> str:
    """Build the text passed to the embedding model.

    辅助函数（非节点）：把一条文档拼成「喂给向量模型」的文本。
    - 把标题、分类、卡种、年份等元数据也拼进去，让向量携带结构化语义，
      检索时这些字段的语义也能被匹配到（例如按卡种/年份提问）。
    """
    return (
        f"{document.title}\n"
        f"Category: {document.category}\n"
        f"Card: {document.card_tier}\n"
        f"Year: {document.effective_year}\n"
        f"{document.content}"
    )


async def embed_documents(state: IngestionState) -> dict:
    """Generate dense embeddings for all validated documents.

    节点 3：向量化（embed）
    - 职责：把所有文档拼成文本后，批量编码成 1024 维稠密向量。
            模型为本地 BGE（bge-large-en-v1.5），一次 encode 全量文本。
    - 输入：state["validated_documents"]。
    - 输出：{"embeddings": [[...1024], ...]}，与文档顺序严格一一对应。
    - 异常：向量条数与文档条数不一致 → ValidationError（防止错位入库）。
    """
    documents = state.get("validated_documents", [])
    # 逐条拼出待编码文本（含元数据）。
    texts = [_document_text(document) for document in documents]
    # 调用本地 embedding 模型批量编码，返回归一化后的稠密向量。
    embeddings = get_embedding_model().encode(texts)
    # 防御性校验：确保向量数量与文档数量一致，否则后面 zip 会错位。
    if len(embeddings) != len(documents):
        msg = "Embedding count does not match document count"
        raise ValidationError(msg)
    return {"embeddings": embeddings}


async def upsert_documents(state: IngestionState) -> dict:
    """Upsert documents and embeddings into PostgreSQL.

    节点 4：写入主表（upsert）
    - 职责：把「文档字段 + 向量」打包成行，UPSERT 进 documents 表
            （doc_id 冲突则更新，实现可重复导入）。同时回读总条数做统计。
    - 输入：state["validated_documents"] + state["embeddings"]。
    - 输出：{"stats": {"upserted": N, "total_documents": M}}。
    - 说明：真正的 SQL 在 repository.upsert_documents 里，这里只组织数据。
    """
    documents = state.get("validated_documents", [])
    embeddings = state.get("embeddings", [])
    rows = []
    # strict=True 保证文档和向量严格一一配对，数量不等会直接抛错。
    for document, embedding in zip(documents, embeddings, strict=True):
        rows.append(
            {
                "doc_id": document.doc_id,
                "title": document.title,
                "category": document.category,
                "card_tier": document.card_tier,
                "effective_year": document.effective_year,
                "content": document.content,
                "embedding": embedding,
            }
        )

    async with session_scope() as session:
        # 执行 UPSERT（search_vector 在 repository 层由 content 等字段生成）。
        affected = await repo_upsert_documents(session, rows)
        # 回读主表总条数，便于日志/报告核对导入结果。
        total = await count_documents(session)
    return {"stats": {"upserted": affected, "total_documents": total}}


async def build_parent_child_chunks_for_ingestion(state: IngestionState) -> dict:
    """Build and persist parent-child chunks for the main retrieval workflow.

    节点 5：构建父子块（build_parent_child）
    - 职责：为「主检索链路」准备 parent-child 分块并入库：
        * parent（父块）：按 policy_code + 分类聚合多篇文档，存完整上下文；
        * child（子块）：父块内每篇文档再切固定窗口，用于精确召回。
      父块、子块都各自向量化后写入 chunk_parents / chunk_children 表。
    - 输入：state["validated_documents"]。
    - 输出：在 stats 里追加 {"parent_chunks": N, "child_chunks": M}。
    - 分块逻辑见 src/eval/chunking.py 的 build_parent_child_chunks。
    """
    # 把强类型模型转回 dict，交给分块函数处理。
    documents = [document.model_dump() for document in state.get("validated_documents", [])]
    # 生成父子块：parents 为聚合块，children 为父块内的小窗口块。
    parents, children = build_parent_child_chunks(documents)
    model = get_embedding_model()

    # 父块：各自编码向量，再附到行数据上。
    parent_rows = [
        {**parent, "embedding": embedding}
        for parent, embedding in zip(
            parents, model.encode([parent["text"] for parent in parents]), strict=True
        )
    ]
    # 子块：各自编码向量（子块数量更多，用于精确检索）。
    child_rows = [
        {**child, "embedding": embedding}
        for child, embedding in zip(
            children, model.encode([child["text"] for child in children]), strict=True
        )
    ]

    async with session_scope() as session:
        # 分别 UPSERT 入 chunk_parents / chunk_children 两张表。
        parent_count = await upsert_chunk_parents(session, parent_rows)
        child_count = await upsert_chunk_children(session, child_rows)

    # 把父子块数量合并进已有 stats，供 report 节点输出。
    stats = dict(state.get("stats", {}))
    stats.update({"parent_chunks": parent_count, "child_chunks": child_count})
    return {"stats": stats}


async def create_indexes(state: IngestionState) -> dict:
    """Create HNSW and GIN indexes if needed.

    节点 6：建索引（create_index）
    - 职责：为各表建立向量索引（HNSW / vector_cosine_ops）和全文索引（GIN），
            SQL 带 IF NOT EXISTS，幂等，可反复执行。
    - 输入：无（依赖全局 settings 里的 m / ef_construction 参数）。
    - 输出：{}（不修改 state，副作用是数据库里多出索引）。
    - 具体建索引语句见 repository.ensure_indexes。
    """
    from src.config import get_settings

    async with session_scope() as session:
        await ensure_indexes(session, get_settings())
    return {}


async def report_ingestion(state: IngestionState) -> dict:
    """Produce final ingestion statistics.

    节点 7：报告（report，终点）
    - 职责：汇总整条导入流水线的统计信息，作为最终输出。
    - 输入：state["stats"]、state["validated_documents"]、state["embeddings"]、state["errors"]。
    - 输出：补全后的 stats，含 validated/embedded/errors 等字段，供 CLI 打印。
    """
    stats = dict(state.get("stats", {}))
    # 校验通过的文档数。
    stats["validated"] = len(state.get("validated_documents", []))
    # 实际生成向量的条数。
    stats["embedded"] = len(state.get("embeddings", []))
    # 累积的错误信息（正常流程应为空）。
    stats["errors"] = list(state.get("errors", []))
    return {"stats": stats}
