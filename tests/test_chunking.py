"""Chunking strategy tests."""

from src.eval.chunking import (
    build_chunk_variants,
    build_parent_child_chunks,
    build_parent_summary,
)


def test_chunk_variants_map_back_to_source_documents() -> None:
    """Every chunk must retain source document IDs."""
    documents = [
        {
            "doc_id": "DOC-1",
            "title": "Policy A",
            "category": "Fees",
            "card_tier": "Apex Platinum",
            "effective_year": "2024",
            "content": "Policy Code: FEE-201-APEX-2024. Annual fee is $495.",
        }
    ]
    variants = build_chunk_variants(documents)
    variants_by_name = {variant["variant"] for variant in variants}
    assert variants_by_name == {"original", "fixed_window", "hierarchical"}
    assert all(
        set(variant["source_doc_ids"]) == {"DOC-1"} for variant in variants
    )


def test_parent_child_chunks_group_by_policy_and_category() -> None:
    """Parent chunks should group documents by policy code and category."""
    documents = []
    for doc_id, card_tier in (("DOC-1", "Platinum"), ("DOC-2", "Freedom")):
        documents.append(
            {
                "doc_id": doc_id,
                "title": f"Title {doc_id}",
                "category": "Balance Transfers",
                "card_tier": card_tier,
                "effective_year": "2024",
                "content": "Policy Code: BT-001-APEX-2024. Fee is 3%.",
            }
        )

    parents, children = build_parent_child_chunks(documents)
    assert len(parents) == 1
    assert set(parents[0]["source_doc_ids"]) == {"DOC-1", "DOC-2"}
    assert children
    assert all(child["parent_id"] == parents[0]["parent_id"] for child in children)
    assert parents[0]["meta"]["policy_code"] == "BT-001-APEX-2024"
    assert set(parents[0]["meta"]["card_tiers"]) == {"Platinum", "Freedom"}


def test_parent_summary_is_concise_and_structured() -> None:
    """Parent summary should expose metadata without full document text."""
    parent = {
        "group_key": "BT-001-APEX-2024|Balance Transfers",
        "source_doc_ids": ["DOC-1", "DOC-2"],
        "text": "very long parent text that should not be used",
        "meta": {
            "policy_code": "BT-001-APEX-2024",
            "category": "Balance Transfers",
            "card_tiers": ["Platinum", "Freedom"],
            "effective_years": ["2024"],
        },
    }
    summary = build_parent_summary(parent)
    assert "Policy group: BT-001-APEX-2024 | Balance Transfers" in summary
    assert "Products: Platinum, Freedom" in summary
    assert "Member documents: DOC-1, DOC-2" in summary
    assert "very long parent text" not in summary
