"""Chunk generation for chunking-strategy comparison."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

WINDOW_SIZE = 160
OVERLAP = 40
_POLICY_CODE_RE = re.compile(r"Policy Code:\s*([A-Z0-9-]+)")


def _chunk_id(prefix: str, value: str) -> str:
    """Create a deterministic chunk ID."""
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def build_chunk_variants(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build original, fixed-window and hierarchical chunk variants."""
    variants: list[dict[str, Any]] = []

    for document in documents:
        doc_id = document["doc_id"]
        original_text = (
            f"{document['title']}\n{document['category']}\n"
            f"{document['card_tier']}\n{document['content']}"
        )
        variants.append(
            {
                "variant": "original",
                "chunk_id": f"original-{doc_id}",
                "source_doc_ids": [doc_id],
                "text": original_text,
                "meta": {"doc_id": doc_id},
            }
        )

        tokens = original_text.split()
        start = 0
        index = 0
        while start < len(tokens):
            window = tokens[start : start + WINDOW_SIZE]
            variants.append(
                {
                    "variant": "fixed_window",
                    "chunk_id": f"fixed-{doc_id}-{index:03d}",
                    "source_doc_ids": [doc_id],
                    "text": " ".join(window),
                    "meta": {
                        "doc_id": doc_id,
                        "window_size": WINDOW_SIZE,
                        "overlap": OVERLAP,
                    },
                }
            )
            index += 1
            if start + WINDOW_SIZE >= len(tokens):
                break
            start += WINDOW_SIZE - OVERLAP

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in documents:
        match = _POLICY_CODE_RE.search(document.get("content", ""))
        policy_code = match.group(1) if match else "NO-POLICY-CODE"
        group_key = f"{policy_code}|{document['category']}|{document['card_tier']}"
        groups[group_key].append(document)

    for group_key, members in groups.items():
        source_doc_ids = [member["doc_id"] for member in members]
        text = "\n\n".join(
            f"{member['title']}\n{member['content']}" for member in members
        )
        variants.append(
            {
                "variant": "hierarchical",
                "chunk_id": _chunk_id("hier", group_key),
                "source_doc_ids": source_doc_ids,
                "text": text,
                "meta": {"group_key": group_key, "document_count": len(members)},
            }
        )

    return variants


def build_parent_child_chunks(
    documents: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build parent-child chunks grouped by policy code and category."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in documents:
        match = _POLICY_CODE_RE.search(document.get("content", ""))
        policy_code = match.group(1) if match else "NO-POLICY-CODE"
        group_key = f"{policy_code}|{document['category']}"
        groups[group_key].append(document)

    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []

    for group_key, members in groups.items():
        parent_id = _chunk_id("parent", group_key)
        parent_text = "\n\n".join(
            f"{member['title']}\n{member['content']}" for member in members
        )
        policy_code, category = group_key.split("|", 1)
        card_tiers = list(dict.fromkeys(member["card_tier"] for member in members))
        effective_years = list(
            dict.fromkeys(member["effective_year"] for member in members)
        )
        parents.append(
            {
                "parent_id": parent_id,
                "group_key": group_key,
                "text": parent_text,
                "source_doc_ids": [member["doc_id"] for member in members],
                "meta": {
                    "group_key": group_key,
                    "document_count": len(members),
                    "policy_code": policy_code,
                    "category": category,
                    "card_tiers": card_tiers,
                    "effective_years": effective_years,
                    "titles": [member["title"] for member in members],
                },
            }
        )

        for member in members:
            doc_id = member["doc_id"]
            child_base_text = (
                f"{member['title']}\n"
                f"Card: {member['card_tier']}\n"
                f"{member['content']}"
            )
            tokens = child_base_text.split()
            start = 0
            index = 0
            while start < len(tokens):
                window = tokens[start : start + WINDOW_SIZE]
                child_key = f"{parent_id}|{doc_id}|{index:03d}"
                children.append(
                    {
                        "child_id": _chunk_id("child", child_key),
                        "parent_id": parent_id,
                        "source_doc_ids": [doc_id],
                        "text": " ".join(window),
                        "section_type": "fixed_window",
                        "meta": {
                            "doc_id": doc_id,
                            "window_size": WINDOW_SIZE,
                            "overlap": OVERLAP,
                        },
                    }
                )
                index += 1
                if start + WINDOW_SIZE >= len(tokens):
                    break
                start += WINDOW_SIZE - OVERLAP

    return parents, children


def build_parent_summary(parent: dict[str, Any], max_chars: int = 600) -> str:
    """Build a concise parent summary from structured metadata."""
    meta = parent.get("meta") or {}
    group_key = str(parent.get("group_key") or meta.get("group_key") or "")
    if "|" in group_key:
        fallback_policy, fallback_category = group_key.split("|", 1)
    else:
        fallback_policy, fallback_category = group_key, ""

    policy_code = meta.get("policy_code") or fallback_policy
    category = meta.get("category") or fallback_category
    lines = [f"Policy group: {policy_code} | {category}"]

    card_tiers = list(meta.get("card_tiers") or [])[:6]
    if card_tiers:
        lines.append("Products: " + ", ".join(card_tiers))

    years = list(meta.get("effective_years") or [])[:5]
    if years:
        lines.append("Effective years: " + ", ".join(years))

    doc_ids = list(parent.get("source_doc_ids") or [])[:8]
    if doc_ids:
        lines.append("Member documents: " + ", ".join(doc_ids))

    summary = "\n".join(lines)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3].rstrip() + "..."
    return summary
