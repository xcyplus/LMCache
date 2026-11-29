# SPDX-License-Identifier: Apache-2.0
"""Aggregate measured DocCache sweep rows and render five experiment figures."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from phase3_sweep import GROUPS, RATIOS


def summarize(rows):
    return {
        "n": len(rows),
        "em": mean(row["em"] for row in rows),
        "f1": mean(row["f1"] for row in rows),
        "first_match": mean(row["first_match"] for row in rows),
        "full_match": mean(row["full_match"] for row in rows),
        "median_ttft_ms": median(row["ttft_ms"] for row in rows),
        "median_prefill_ms": median(row["prefill_ms"] for row in rows),
        "median_request_ms": median(row["request_ms"] for row in rows),
        "median_blend_ms": median(row["blend_ms"] or 0 for row in rows),
        "median_blend_compute_ms": median(row["blend_compute_ms"] for row in rows),
        "median_selected_prefix": median(row["selected_prefix"] for row in rows),
        "median_selected_docs": median(row["selected_docs"] for row in rows),
        "median_attention_queries": median(row["total_attention_queries"] for row in rows),
        "evidence_coverage": (
            sum(row["selected_evidence_tokens"] for row in rows)
            / sum(row["evidence_tokens"] for row in rows)
        ),
        "median_document_read_ms": median(
            sum(doc["read_ms"] for doc in row["documents"]) for row in rows
        ),
    }


def report(rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out.mkdir(parents=True, exist_ok=True)
    buckets = defaultdict(list)
    for row in rows:
        scopes = [row["group"]]
        if row["group"] != "diagnostic":
            scopes.extend(("all", f"length:{row['doc_sizes'][0]}", f"count:{len(row['doc_sizes'])}"))
        for scope in scopes:
            buckets[(scope, row["strategy"], row["ratio"])].append(row)
    summary = {key: summarize(repeats) for key, repeats in buckets.items()}
    with (out / "summary.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, ["scope", "strategy", "ratio", *next(iter(summary.values()))])
        writer.writeheader()
        for (scope, strategy, ratio), values in summary.items():
            writer.writerow(dict(scope=scope, strategy=strategy, ratio=ratio, **values))

    # Report an exploratory floor under an explicit acceptance rule.
    max_quality_loss = 0.05
    minimum_full_match = 0.90
    floors = {}
    for scope in ("all", *GROUPS):
        baseline = summary[(scope, "full", None)]
        eligible = [
            ratio
            for ratio in RATIOS
            if (scope, "blend", ratio) in summary
            and all(
                summary[(scope, "blend", ratio)][metric] >= baseline[metric] - max_quality_loss
                for metric in ("em", "f1")
            )
        ]
        floors[scope] = {
            "quality_floor_percent": min(eligible, default=None),
            "quality_and_fidelity_floor_percent": next(
                (r for r in eligible if summary[(scope, "blend", r)]["full_match"] >= minimum_full_match),
                None,
            ),
        }
    (out / "floors.json").write_text(
        json.dumps({
            "max_em_and_f1_loss": max_quality_loss,
            "min_full_output_match": minimum_full_match,
            "scopes": floors,
        }, indent=2),
        encoding="utf8",
    )

    ratios = [ratio for ratio in RATIOS if ("all", "blend", ratio) in summary]
    population = summary[("all", "full", None)]["n"]
    colors = ["#187b78", "#a84939", "#565098", "#46648a", "#83632d"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#26334b",
        "axes.titleweight": "bold",
        "grid.alpha": 0.25,
    })

    def save(fig, ax, title, xlabel, ylabel, filename, percent=False, note=""):
        ax.set_title(title, loc="left", pad=15)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0, 1.035)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.20),
            ncol=3, frameon=False, fontsize=9,
        )
        fig.text(
            0.12, 0.015,
            f"{population} HotpotQA workloads · RTX 4090 · Mistral-7B-Instruct-v0.2{note}",
            fontsize=9, color="#44536c",
        )
        fig.tight_layout(rect=(0, .05, 1, 1))
        fig.savefig(out / filename, dpi=170, facecolor="white")
        plt.close(fig)

    def ratio_plot(metrics, title, ylabel, filename, percent=False):
        fig, ax = plt.subplots(figsize=(8.6, 4.7))
        for index, (field, label) in enumerate(metrics):
            color = colors[index]
            values = [summary[("all", "blend", ratio)][field] for ratio in ratios]
            ax.plot(ratios, values, "o-", color=color, label=f"CacheBlend {label}".rstrip())
            ax.axhline(
                summary[("all", "full", None)][field], color=color, linestyle="--",
                alpha=0.65, label=f"Full Prefill {label}".rstrip(),
            )
            ax.scatter(
                0, summary[("all", "direct", 0)][field], marker="D", s=47,
                edgecolor=color, facecolor="white", zorder=4,
                label=f"Direct Reuse {label}".rstrip(),
            )
        ax.set_xticks(ratios)
        save(fig, ax, title, "Configured document recompute (%)", ylabel, filename, percent)

    ratio_plot(
        [("median_ttft_ms", "")], "Recompute ratio and time to first token",
        "Median TTFT (ms)", "01-ratio-ttft.png",
    )
    ratio_plot(
        [("em", "EM"), ("f1", "F1")], "Recompute ratio and answer quality",
        "Answer score", "02-ratio-em-f1.png", True,
    )
    ratio_plot(
        [("first_match", "first token"), ("full_match", "full output")],
        "Greedy token agreement with Full Prefill", "Agreement",
        "03-ratio-agreement.png", True,
    )

    for axis, xlabel, title, filename in (
        ("length", "Tokens per document", "TTFT by document length", "04-length-ttft.png"),
        ("count", "Documents per request", "TTFT by document count", "05-count-ttft.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.6, 4.7))
        levels = sorted({
            int(scope.split(":")[1]) for scope, _, _ in summary if scope.startswith(f"{axis}:")
        })
        for color, (strategy, ratio, label) in zip(colors, (
            ("full", None, "Full Prefill"),
            ("direct", 0, "Direct Reuse"),
            ("blend", 15, "CacheBlend 15%"),
            ("blend", 50, "CacheBlend 50%"),
            ("blend", 100, "CacheBlend 100%"),
        ), strict=True):
            if all((f"{axis}:{level}", strategy, ratio) in summary for level in levels):
                values = [summary[(f"{axis}:{level}", strategy, ratio)]["median_ttft_ms"] for level in levels]
                ax.plot(levels, values, "o-", color=color, label=label)
        ax.set_xticks(levels)
        other_axis = "document count" if axis == "length" else "document length"
        save(
            fig, ax, title, xlabel, "Median TTFT (ms)", filename,
            note=f" · {other_axis} varies across groups",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report([json.loads(line) for line in args.rows.read_text(encoding="utf8").splitlines()], args.output)
