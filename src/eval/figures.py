"""Generate evaluation figures aligned with the technical assessment (Task 3).

Reads reports/retrieval_metrics.json and writes a set of clear, presentation-ready
charts into reports/figures/:
  - baseline_vs_enhanced.png        检索质量对比（Recall/Precision/NDCG/MRR）
  - serving_policy.png              上线服务策略（精度-召回-返回条数）
  - hnsw_ef_search_tuning.png       HNSW ef_search 调参（Recall/NDCG vs 延迟）
  - chunking_comparison.png         分块策略对比
  - latency_comparison.png          检索/端到端延迟 P50/P95

Usage: python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METRICS = Path("reports/retrieval_metrics.json")
FIGDIR = Path("reports/figures")

NAVY = "#1E2761"
ICE = "#8FA6D8"
AMBER = "#F9A03F"
TEAL = "#0D9488"
INK = "#1E293B"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})


def _load() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))


def _bar_kwargs(ax, title, ylabel="Score"):
    ax.set_title(title, pad=12)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_quality(d: dict) -> Path:
    base, enh = d["baseline"], d["enhanced"]
    metrics = [("recall@10", "Recall@10"), ("precision@10", "Precision@10"),
               ("ndcg@10", "NDCG@10"), ("mrr", "MRR"),
               ("recall@5", "Recall@5"), ("precision@5", "Precision@5"),
               ("ndcg@5", "NDCG@5")]
    labels = [m[1] for m in metrics]
    bvals = [base[m[0]] for m in metrics]
    evals = [enh[m[0]] for m in metrics]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    w = 0.38
    b1 = ax.bar(x - w / 2, bvals, w, label="Baseline", color=ICE)
    b2 = ax.bar(x + w / 2, evals, w, label="Enhanced", color=NAVY)
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    _bar_kwargs(ax, "Retrieval Quality: Baseline vs Enhanced (same @K budget)")
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    p = FIGDIR / "baseline_vs_enhanced.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_serving(d: dict) -> Path:
    bs = d.get("baseline_serving", {})
    es = d.get("enhanced_serving", {})
    metrics = [("recall@returned", "Recall@ret"), ("precision@returned", "Precision@ret"),
               ("mrr", "MRR"), ("ndcg@returned", "NDCG@ret")]
    labels = [m[1] for m in metrics]
    bvals = [bs.get(m[0], 0) for m in metrics]
    evals = [es.get(m[0], 0) for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [3, 1]})
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.38
    b1 = ax.bar(x - w / 2, bvals, w, label="Baseline", color=ICE)
    b2 = ax.bar(x + w / 2, evals, w, label="Enhanced", color=TEAL)
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    _bar_kwargs(ax, "Serving Policy: both apply the same dynamic cliff truncation")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))

    ax2 = axes[1]
    bars = ax2.bar(["Baseline", "Enhanced"],
                   [bs.get("avg_returned", 0), es.get("avg_returned", 0)],
                   color=[ICE, TEAL], width=0.55)
    for bar in bars:
        ax2.annotate(f"{bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     ha="center", va="bottom", fontsize=11, color=INK)
    ax2.set_title("Avg Returned Docs", pad=12)
    ax2.set_ylabel("条数")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_ylim(0, max(bs.get("avg_returned", 0), es.get("avg_returned", 0)) * 1.25)
    fig.tight_layout()
    p = FIGDIR / "serving_policy.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_tuning(d: dict) -> Path:
    tuning = d.get("tuning", {})
    if not tuning:
        return FIGDIR / "hnsw_ef_search_tuning.png"
    efs = sorted(tuning, key=int)
    recall = [tuning[e]["recall@10"] for e in efs]
    ndcg = [tuning[e]["ndcg@10"] for e in efs]
    p95 = [tuning[e]["retrieval_p95_ms"] for e in efs]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(efs))
    ax.plot(x, recall, "o-", color=NAVY, label="Recall@10", linewidth=2, markersize=8)
    ax.plot(x, ndcg, "s-", color=TEAL, label="NDCG@10", linewidth=2, markersize=8)
    for xi, r in zip(x, recall):
        ax.annotate(f"{r:.4f}", (xi, r), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels([f"ef_search={e}" for e in efs])
    _bar_kwargs(ax, "HNSW ef_search Tuning (dense baseline)")
    ax.set_ylim(min(recall + ndcg) - 0.01, max(recall + ndcg) + 0.02)
    ax2 = ax.twinx()
    ax2.plot(x, p95, "^--", color=AMBER, label="Retrieval P95 (ms)", linewidth=1.8, markersize=8)
    ax2.set_ylabel("P95 (ms)", color=AMBER)
    ax2.tick_params(axis="y", labelcolor=AMBER)
    ax2.spines["top"].set_visible(False)
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, frameon=False, loc="lower right")
    fig.tight_layout()
    p = FIGDIR / "hnsw_ef_search_tuning.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_chunking(d: dict) -> Path:
    chunk = d.get("chunking", {})
    if not chunk:
        return FIGDIR / "chunking_comparison.png"
    keys = list(chunk.keys())
    metrics = [("recall@10", "Recall@10"), ("precision@10", "Precision@10"),
               ("ndcg@10", "NDCG@10"), ("mrr", "MRR")]
    labels = [m[1] for m in metrics]
    x = np.arange(len(labels))
    w = 0.8 / len(keys)
    colors = [ICE, AMBER, TEAL, NAVY]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, k in enumerate(keys):
        vals = [chunk[k].get(m[0], 0) for m in metrics]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=k, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    _bar_kwargs(ax, "Chunking Strategy Comparison")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    p = FIGDIR / "chunking_comparison.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def fig_latency(d: dict) -> Path:
    base, enh = d["baseline"], d["enhanced"]
    # 索引检索(dense) 与 完整检索链路 的 P50/P95
    systems = ["Baseline\n(dense index)", "Enhanced\n(dense+sparse+rerank)"]
    p50 = [base.get("retrieval_p50_ms", 0), enh.get("retrieval_p50_ms", 0)]
    p95 = [base.get("retrieval_p95_ms", 0), enh.get("retrieval_p95_ms", 0)]

    x = np.arange(len(systems))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w / 2, p50, w, label="P50", color=ICE)
    b2 = ax.bar(x + w / 2, p95, w, label="P95", color=NAVY)
    for bars in (b1, b2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.1f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(100, color=AMBER, linestyle="--", linewidth=1.2)
    ax.annotate("100ms target (index retrieval)", (len(systems) - 0.5, 100),
                ha="right", va="bottom", fontsize=9, color=AMBER)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=10)
    _bar_kwargs(ax, "Latency: P50 / P95 (ms)", "ms")
    ax.set_ylim(0, max(p95) * 1.25)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    p = FIGDIR / "latency_comparison.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return p


def generate_all(data: dict, figures_dir: Path | str | None = None) -> list[Path]:
    """Generate all evaluation figures from a metrics dict.

    Args:
        data: metrics dict (same shape as reports/retrieval_metrics.json).
        figures_dir: output directory; defaults to reports/figures.

    Returns:
        List of written file paths.
    """
    global FIGDIR  # noqa: PLW0603
    if figures_dir is not None:
        FIGDIR = Path(figures_dir)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    return [
        fig_quality(data),
        fig_serving(data),
        fig_tuning(data),
        fig_chunking(data),
        fig_latency(data),
    ]


def main() -> None:
    d = _load()
    for p in generate_all(d):
        print("wrote", p)


if __name__ == "__main__":
    main()
