# SPDX-License-Identifier: Apache-2.0
"""Summarize measured multi-Session trials and render the serving comparisons."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from session_benchmark import STRATEGIES, percentile


def key(row):
    return (
        row["strategy"], row["distribution"], row["repeat_target"],
        row["cache_state"], row["sessions"],
    )


def load(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def analyze(data, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    cells, requests = defaultdict(list), defaultdict(list)
    for strategy in STRATEGIES:
        for row in load(data / f"{strategy}.jsonl"):
            cells[key(row)].append(row)
        for row in load(data / f"{strategy}-requests.jsonl"):
            requests[key(row)].append(row)

    def mid(series, name):
        values = [row[name] for row in series if row.get(name) is not None]
        return median(values) if values else None

    summary = {}
    for cell, series in sorted(cells.items()):
        reqs = requests[cell]
        assert len({row["repeat"] for row in series}) == len(series)
        assert len(reqs) == sum(row["requests"] for row in series)
        row = dict(zip(
            ("strategy", "distribution", "repeat_target", "cache_state", "sessions"),
            cell, strict=True,
        ))
        row.update(
            repetitions=len(series), requests=len(reqs),
            requests_per_s=mid(series, "requests_per_s"),
            output_tokens_per_s=mid(series, "output_tokens_per_s"),
            input_prompt_tokens_per_s=mid(series, "input_prompt_tokens_per_s"),
            native_prefill_tokens_per_s=mid(series, "native_prefill_tokens_per_s"),
            independent_prefill_tokens_per_s=mid(series, "independent_prefill_tokens_per_s"),
            cross_session_repeat_rate=mid(series, "cross_session_repeat_rate"),
            realized_repeat_rate=mid(series, "realized_repeat_rate"),
            average_inflight=mid(series, "avg_inflight_during_steps"),
            max_inflight=max(r["max_inflight"] for r in series),
            independent_prefills=mid(series, "independent_prefills"),
            duplicate_prefills=mid(series, "duplicate_prefills"),
            first_wave_duplicate_prefills=mid(series, "first_wave_duplicate_prefills"),
            first_wave_repeated_docs=mid(series, "first_wave_repeated_docs"),
            doc_hit_rate=mid(series, "doc_hit_rate"),
            em=mean(r["em"] for r in reqs), f1=mean(r["f1"] for r in reqs),
            gpu_pct=mid(series, "gpu_utilization_pct"),
            peak_gpu_mib=mid(series, "gpu_peak_mib"),
            peak_rss_bytes=mid(series, "rss_peak_bytes"),
            peak_cuda_bytes=mid(series, "cuda_peak_allocated_bytes"),
            ssd_read_mib_s=median(
                r["device_read_bytes"] / r["seconds"] / 2**20
                for r in series if "device_read_bytes" in r
            ) if "device_read_bytes" in series[0] else None,
            process_read_mib_s=median(r["process_read_bytes"] / r["seconds"] / 2**20 for r in series),
            process_write_mib_s=median(r["process_write_bytes"] / r["seconds"] / 2**20 for r in series),
            mean_cpu_cores=median(r["cpu_seconds"] / r["seconds"] for r in series),
            ssd_read_iops=median(r["device_reads"] / r["seconds"] for r in series)
            if "device_reads" in series[0] else None,
            ssd_write_iops=median(r["device_writes"] / r["seconds"] for r in series)
            if "device_writes" in series[0] else None,
            ssd_io_read_latency_ms=mid([
                {"value": r["device_read_ms"] / r["device_reads"]}
                for r in series if r.get("device_reads", 0)
            ], "value"),
            ssd_io_write_latency_ms=mid([
                {"value": r["device_write_ms"] / r["device_writes"]}
                for r in series if r.get("device_writes", 0)
            ], "value"),
        )
        for name in ("ttft_ms", "e2e_ms", "queue_ms", "prefill_ms"):
            values = [r[name] for r in reqs if r.get(name) is not None]
            row[f"{name}_p50"] = median(values) if values else None
            row[f"{name}_p95"] = percentile(values) if values else None
        summary[cell] = row

    def write_table(name, rows):
        if not rows:
            return
        with (out / name).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_table("summary.csv", list(summary.values()))
    comparisons = []
    for cell, row in summary.items():
        if cell[0] != "doccache":
            continue
        ref = ("full", *cell[1:])
        base = summary.get(ref)
        if base is None:
            continue
        rates = {r["repeat"]: r["requests_per_s"] for r in cells[ref]}
        faster = [
            r["requests_per_s"] > rates[r["repeat"]]
            for r in cells[cell] if r["repeat"] in rates
        ]
        quality = row["em"] >= base["em"] - .05 and row["f1"] >= base["f1"] - .05
        latency = row["ttft_ms_p95"] <= base["ttft_ms_p95"] * 1.20
        output = {
            name: row[name] for name in (
                "distribution", "repeat_target", "cache_state", "sessions", "doc_hit_rate"
            )
        }
        for alternative in ("lmcache", "cacheblend"):
            compared = summary.get((alternative, *cell[1:]))
            output[f"throughput_vs_{alternative}"] = (
                row["requests_per_s"] / compared["requests_per_s"] if compared else None
            )
        comparisons.append(dict(
            **output, throughput_ratio=row["requests_per_s"] / base["requests_per_s"],
            p95_ttft_ratio=row["ttft_ms_p95"] / base["ttft_ms_p95"],
            em_difference=row["em"] - base["em"], f1_difference=row["f1"] - base["f1"],
            paired_repeats=len(faster), quality_gate=quality, latency_gate=latency,
            observed_break_even=bool(len(faster) >= 2 and all(faster) and quality and latency),
        ))
    write_table("break-even.csv", comparisons)

    cold = []
    for cell in cells:
        if cell[0] != "doccache" or cell[3] != "cold":
            continue
        reference = ("full", *cell[1:])
        for repeat in sorted({row["repeat"] for row in cells[cell]}):
            doc_times, full_times = (
                sorted(row["completion_ms"] for row in requests[trial] if row["repeat"] == repeat)
                for trial in (cell, reference)
            )
            if not full_times:
                continue
            differences = [a - b for a, b in zip(doc_times, full_times, strict=True)]
            last_behind = next(
                (i for i in range(len(differences) - 1, -1, -1) if differences[i] > 0),
                -1,
            )
            first_sustained = last_behind + 2
            cold.append(dict(
                distribution=cell[1], repeat_target=cell[2], sessions=cell[4],
                repeat=repeat, compared_requests=len(differences),
                sustained_payback_request=first_sustained if first_sustained <= len(differences) else None,
                final_doccache_minus_full_ms=differences[-1],
            ))
    write_table("cold-payback.csv", cold)

    inks = dict(zip(STRATEGIES, ("#24385f", "#2b7e77", "#ab5738", "#7458a1"), strict=True))
    names = dict(full="Full Prefill", lmcache="LMCache", cacheblend="CacheBlend", doccache="DocCache")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    def plot_series(ax, field, distribution="uniform", rate=50, state="warm"):
        for strategy in STRATEGIES:
            x, y = [], []
            for n in (1, 2, 4, 8, 16):
                row = summary.get((strategy, distribution, rate, state, n))
                if row and row.get(field) is not None:
                    x.append(n)
                    y.append(row[field])
            if x:
                ax.plot(x, y, "o-", label=names[strategy], color=inks[strategy])
        ax.set_xticks((1, 2, 4, 8, 16))
        ax.set_xlabel("Concurrent sessions")
        ax.grid(axis="y", alpha=.25)

    def save(fig, filename, note):
        fig.text(.1, .025, note, color="#475568", fontsize=8)
        fig.tight_layout(rect=(0, .06, 1, 1))
        fig.savefig(out / filename, dpi=165)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    plot_series(ax, "requests_per_s")
    ax.set(title="Serving throughput under concurrent RAG requests", ylabel="Requests/s")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=4, frameon=False)
    save(fig, "01-throughput.png", "Uniform trace · 50% repeated documents · limited prewarm")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, label in zip(axes, ("p50", "p95"), strict=True):
        plot_series(ax, "ttft_ms_" + label)
        ax.set(title=f"{label.upper()} time to first token", ylabel="TTFT (ms)")
    axes[0].legend(frameon=False)
    save(fig, "02-ttft.png", "Uniform trace · 50% repeated documents · limited prewarm")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, layout in zip(axes, ("uniform", "zipf"), strict=True):
        for n in (1, 2, 4, 8, 16):
            pts = [
                (r["repeat_target"], r["throughput_ratio"]) for r in comparisons
                if r["distribution"] == layout and r["cache_state"] == "warm" and r["sessions"] == n
            ]
            if pts:
                x, y = zip(*sorted(pts), strict=True)
                ax.plot(x, y, "o-", label=f"{n} sessions")
        ax.axhline(1, linestyle="--", color="#777777", linewidth=1)
        ax.set(title=layout.title(), xlabel="Document repeats (%)")
        ax.set_xticks((20, 50, 80))
    axes[0].set_ylabel("DocCache / Full Prefill requests/s")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "03-repeat-rate.png", "Limited prewarm · the dashed line is throughput parity")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    sizes = [c[4] for c in cells if c[:4] == ("doccache", "uniform", 50, "cold")]
    chosen_sessions = 4 if 4 in sizes else max(sizes, default=1)
    for strategy in STRATEGIES:
        values = [
            r for r in requests[(strategy, "uniform", 50, "cold", chosen_sessions)]
            if r["repeat"] == 0
        ]
        if values:
            ordered = sorted(values, key=lambda r: r["completion_ms"])
            ax.plot(range(1, len(ordered) + 1), [r["completion_ms"] / 1000 for r in ordered],
                    label=names[strategy], color=inks[strategy])
    ax.set(title="Cumulative time from a cold document cache", xlabel="Completed requests", ylabel="Elapsed time (s)")
    ax.legend(frameon=False)
    save(fig, "04-cold-ramp.png", f"Uniform trace · 50% repeats · {chosen_sessions} concurrent sessions · first replay")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (field, title, ylabel) in zip(axes, (
        ("ssd_read_mib_s", "Block device reads", "MiB/s"),
        ("gpu_pct", "GPU activity", "Utilization (%)"),
        ("peak_gpu_mib", "GPU memory", "Peak MiB observed"),
    ), strict=True):
        plot_series(ax, field)
        ax.set(title=title, ylabel=ylabel)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "05-resources.png", "Uniform trace · 50% repeats · limited prewarm · device counters include host activity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.data, args.output)
