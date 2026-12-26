"""Generate portfolio-ready Matplotlib charts directly from `evals/results/latest_eval.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RAG retrieval ablation and Ragas metrics.")
    parser.add_argument("--input", default="evals/results/latest_eval.json")
    parser.add_argument("--out-dir", default="docs/images")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    k = data["k"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Retrieval Ablation Bar Chart
    modes = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    labels = ["Dense Only", "BM25 Only", "Hybrid (RRF)", "Hybrid + Rerank"]
    metrics = [f"hit@{k}", f"recall@{k}", f"mrr@{k}", f"ndcg@{k}"]
    metric_labels = [f"Hit@{k}", f"Recall@{k}", f"MRR@{k}", f"nDCG@{k}"]
    palette = ["#334155", "#0284C7", "#0F766E", "#D97706"]

    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    for i, (mode, label, color) in enumerate(zip(modes, labels, palette, strict=True)):
        vals = [data["retrieval_ablation"][mode][m] for m in metrics]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5, color="#1E293B", xytext=(0, 2),
                        textcoords="offset points")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=10, color="#1E293B")
    ax.set_title(f"Retrieval Ablation on Internal Docs Corpus (top-{k})", fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10, color="#1E293B")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))

    fig.tight_layout()
    ablation_path = out_dir / "retrieval_ablation.png"
    fig.savefig(ablation_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {ablation_path}")

    # 2. Optional Ragas Summary Chart
    if data.get("ragas") and data["ragas"].get("summary"):
        summary = data["ragas"]["summary"]
        r_keys = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
        r_labels = ["Faithfulness", "Answer Relevancy", "Context Recall", "Context Precision"]
        r_vals = [summary[key] for key in r_keys]

        fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=180)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#F8FAFC")
        bars = ax.barh(r_labels[::-1], r_vals[::-1], color=["#0284C7", "#0F766E", "#4F46E5", "#15803D"], height=0.55)
        for bar, val in zip(bars, r_vals[::-1], strict=True):
            ax.text(min(val + 0.02, 1.02), bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                    va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.set_xlim(0, 1.12)
        ax.set_title(
            f"Ragas v0.4.4+ Evaluation ({data['ragas']['judge_model']}, n={data['ragas']['n_samples']})",
            fontsize=12.5, fontweight="bold", color="#0F172A", pad=10,
        )
        ax.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        ragas_path = out_dir / "ragas_eval_summary.png"
        fig.savefig(ragas_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {ragas_path}")


if __name__ == "__main__":
    main()
