"""Evaluation report writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import Settings  # noqa: E402


def _fmt(value: float) -> str:
    """Format a metric value."""
    return f"{value:.4f}"


def _metric_table(
    title: str,
    columns: list[str],
    rows: list[tuple[str, list[float]]],
) -> list[str]:
    """Render a markdown metric table."""
    lines = [f"### {title}", ""]
    lines.append("| System | " + " | ".join(columns) + " |")
    lines.append("|" + "---|" * (len(columns) + 1))
    for name, values in rows:
        rendered = " | ".join(_fmt(value) for value in values)
        lines.append(f"| {name} | {rendered} |")
    lines.append("")
    return lines


def write_report(data: dict[str, Any], settings: Settings) -> Path:
    """Write results.md, metrics.json and a comparison figure."""
    results_dir = Path(settings.results_dir)
    figures_dir = Path(settings.figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report_path = results_dir / "results.md"
    baseline = data["baseline"]
    enhanced = data["enhanced"]
    tuning = data["tuning"]
    chunking = data["chunking"]
    parent_child = data.get("parent_child", {})
    llm_judge = data.get("llm_judge", {})

    core_columns = [
        "Recall@5",
        "Precision@5",
        "NDCG@5",
        "Recall@10",
        "Precision@10",
        "NDCG@10",
        "MRR",
    ]

    def core_values(item: dict[str, float]) -> list[float]:
        return [
            item["recall@5"],
            item["precision@5"],
            item["ndcg@5"],
            item["recall@10"],
            item["precision@10"],
            item["ndcg@10"],
            item["mrr"],
        ]

    lines = [
        "# Evaluation Results",
        "",
        f"Benchmark queries: {data['query_count']}",
        "",
        "## Setup",
        "",
        "- Baseline: dense-only pgvector retrieval.",
        "- Enhanced: dense + tsvector retrieval, RRF fusion, BGE reranking.",
        f"- Model: {settings.embedding_model_path.name} with "
        f"{settings.reranker_model_path.name}.",
        f"- Answer generation: {data.get('generation_mode', 'extractive')}.",
        f"- Runtime `ef_search`: {settings.ef_search_values[0]}.",
        "- Metrics are computed against the original `relevant_doc_ids`.",
        "",
        "## Baseline vs Enhanced",
        "",
    ]
    lines += _metric_table(
        "Retrieval quality",
        core_columns,
        [
            ("Baseline", core_values(baseline)),
            ("Enhanced", core_values(enhanced)),
        ],
    )

    latency_columns = [
        "Retrieval P50 (ms)",
        "Retrieval P95 (ms)",
        "End-to-end P50 (ms)",
        "End-to-end P95 (ms)",
    ]
    lines += _metric_table(
        "Latency",
        latency_columns,
        [
            (
                "Baseline",
                [
                    baseline["retrieval_p50_ms"],
                    baseline["retrieval_p95_ms"],
                    baseline["end_to_end_p50_ms"],
                    baseline["end_to_end_p95_ms"],
                ],
            ),
            (
                "Enhanced",
                [
                    enhanced["retrieval_p50_ms"],
                    enhanced["retrieval_p95_ms"],
                    enhanced["end_to_end_p50_ms"],
                    enhanced["end_to_end_p95_ms"],
                ],
            ),
        ],
    )

    if llm_judge:
        lines += _metric_table(
            "LLM-as-a-Judge (0-1, higher is better)",
            ["Context Relevance", "Faithfulness", "Judged Cases"],
            [
                (
                    llm_judge.get("judge_model", "LLM judge"),
                    [
                        llm_judge["context_relevance"],
                        llm_judge["faithfulness"],
                        float(llm_judge.get("judged_cases", 0)),
                    ],
                )
            ],
        )

    lines += _metric_table(
        "HNSW ef_search tuning (dense baseline)",
        ["Recall@10", "NDCG@10", "Retrieval P50 (ms)", "Retrieval P95 (ms)"],
        [
            (
                f"ef_search={ef}",
                [
                    item["recall@10"],
                    item["ndcg@10"],
                    item["retrieval_p50_ms"],
                    item["retrieval_p95_ms"],
                ],
            )
            for ef, item in tuning.items()
        ],
    )

    lines += _metric_table(
        "Chunking strategy comparison",
        ["Recall@10", "Precision@10", "MRR", "NDCG@10", "P50 (ms)", "P95 (ms)"],
        [
            (
                variant,
                [
                    item["recall@10"],
                    item["precision@10"],
                    item["mrr"],
                    item["ndcg@10"],
                    item["retrieval_p50_ms"],
                    item["retrieval_p95_ms"],
                ],
            )
            for variant, item in chunking.items()
        ],
    )

    if parent_child:
        lines += _metric_table(
            "Parent-child chunking comparison",
            ["Recall@10", "Precision@10", "MRR", "NDCG@10", "P50 (ms)", "P95 (ms)"],
            [
                (
                    variant,
                    [
                        item["recall@10"],
                        item["precision@10"],
                        item["mrr"],
                        item["ndcg@10"],
                        item["retrieval_p50_ms"],
                        item["retrieval_p95_ms"],
                    ],
                )
                for variant, item in parent_child.items()
            ],
        )

    delta_recall = enhanced["recall@10"] - baseline["recall@10"]
    delta_ndcg = enhanced["ndcg@10"] - baseline["ndcg@10"]
    lines += [
        "## Visualization",
        "",
        "![Baseline vs Enhanced](figures/baseline_vs_enhanced.png)",
        "",
        "## Conclusion",
        "",
        f"Enhanced changes Recall@10 by {delta_recall:+.4f} and NDCG@10 by "
        f"{delta_ndcg:+.4f} compared with the dense-only baseline. "
        "Latency is reported for both index retrieval and the complete pipeline; "
        "the sub-100ms target applies to index retrieval, while reranking is "
        "reported separately.",
        "",
        "The chunking experiment maps every chunk back to its source `doc_id` set "
        "so that all systems are evaluated against the same gold labels.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    figure_path = figures_dir / "baseline_vs_enhanced.png"
    labels = ["Recall@10", "NDCG@10", "MRR"]
    baseline_values = [baseline["recall@10"], baseline["ndcg@10"], baseline["mrr"]]
    enhanced_values = [enhanced["recall@10"], enhanced["ndcg@10"], enhanced["mrr"]]
    x_positions = range(len(labels))
    plt.figure(figsize=(8, 5))
    plt.bar([x - 0.18 for x in x_positions], baseline_values, width=0.36, label="Baseline")
    plt.bar([x + 0.18 for x in x_positions], enhanced_values, width=0.36, label="Enhanced")
    plt.xticks(list(x_positions), labels)
    plt.ylabel("Score")
    plt.title("Baseline vs Enhanced Retrieval Quality")
    plt.ylim(0, max(baseline_values + enhanced_values + [0.1]) * 1.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=160)
    plt.close()

    return report_path
