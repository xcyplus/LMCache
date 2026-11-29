# SPDX-License-Identifier: Apache-2.0
"""Summarize raw Step 6 results without treating incomplete runs as complete."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def values(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def percent(values, p):
    if not values:
        return None
    items = sorted(values)
    position = (len(items) - 1) * p
    lower = int(position)
    return items[lower] + (items[min(lower + 1, len(items) - 1)] - items[lower]) * (position - lower)


def paired_interval(pairs, metric):
    if not pairs:
        return (None, None, None)
    differences = [100 * (row[metric] - full[metric]) for full, row in pairs]
    rng = Random(612)
    estimates = [mean(rng.choices(differences, k=len(differences))) for _ in range(2000)]
    return mean(differences), percent(estimates, 0.025), percent(estimates, 0.975)


def write_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def status(root, task):
    path = root / f"{task}.exit"
    if path.exists():
        return "ok" if path.read_text().strip() == "0" else "failed"
    return "no_exit_marker"


def summarize_single(root):
    output = []
    for phase in ("A1", "D", "E", "F"):
        path = root / phase / "rows.jsonl"
        if not path.exists():
            continue
        config_path = root / phase / "run.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        groups = defaultdict(list)
        for row in read_rows(path):
            groups[row["group"], row["strategy"], row["ratio"]].append(row)
        for (length, strategy, ratio), rows in sorted(groups.items(), key=lambda item: str(item[0])):
            quality = {row["case"]: row for row in rows if "quality_em" in row}
            pairs = [
                (full, row) for row in quality.values()
                for full in groups.get((length, "full", None), [])
                if full["case"] == row["case"] and "quality_em" in full
            ]
            info = {
                "phase": phase, "stage_status": status(root, phase), "document_tokens": length,
                "read_checksum_enabled": config.get("verify_document_read_checksum"),
                "strategy": strategy, "requested_recompute_pct": ratio, "perf_samples": len(rows),
                "quality_questions": len(quality), "ttft_p50_ms": percent(values(rows, "ttft_ms"), 0.5),
                "ttft_p95_ms": percent(values(rows, "ttft_ms"), 0.95),
                "e2e_p50_ms": percent(values(rows, "request_ms"), 0.5),
                "blend_gpu_p50_ms": percent(values(rows, "blend_compute_ms"), 0.5),
                "board_peak_pct": max(values(rows, "board_peak_occupancy_pct"), default=None),
                "extra_pytorch_peak_gib": max((r["peak_allocated_bytes"] - r["allocated_before_bytes"] for r in rows), default=0) / 2**30,
                "em_pct": 100 * mean(r["quality_em"] for r in quality.values()) if quality else None,
                "f1_pct": 100 * mean(r["quality_f1"] for r in quality.values()) if quality else None,
                "full_correct_doccache_wrong": sum(full["quality_em"] > row["quality_em"] for full, row in pairs) if pairs else None,
                "full_wrong_doccache_correct": sum(full["quality_em"] < row["quality_em"] for full, row in pairs) if pairs else None,
            }
            if phase == "F" and strategy != "full":
                total = sum(row.get("evidence_tokens", 0) for row in rows)
                info["evidence_selected_pct"] = 100 * sum(row.get("selected_evidence_tokens", 0) for row in rows) / total if total else None
                info["em_delta_pp"], info["em_ci_low_pp"], info["em_ci_high_pp"] = paired_interval(pairs, "quality_em")
                info["f1_delta_pp"], info["f1_ci_low_pp"], info["f1_ci_high_pp"] = paired_interval(pairs, "quality_f1")
            if phase == "E" and strategy == "cold":
                full = groups.get((length, "full", None), [])
                hot = groups.get((length, "blend", ratio), [])
                building = median(sum(d["prefill_ms"] + d["write_ms"] for d in r["documents"]) for r in rows)
                saving = median(values(full, "ttft_ms")) - median(values(hot, "ttft_ms")) if full and hot else None
                info.update(
                    kv_files_gib=median(sum(r["kv_file_sizes"]) for r in rows) / 2**30,
                    doc_prefill_p50_ms=median(sum(d["prefill_ms"] for d in r["documents"]) for r in rows),
                    doc_save_total_p50_ms=median(sum(d["write_ms"] for d in r["documents"]) for r in rows),
                    fsync_p50_ms=median(sum(r.get("fsync_ms", [])) for r in rows),
                    warm_ttft_saving_ms=saving,
                    estimated_warm_hits_to_amortize=math.ceil(building / saving) if saving and saving > 0 else None,
                )
            output.append(info)
    return output


def summarize_sessions(root):
    output = []
    for folder in sorted(root.glob("A[23]_*")):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.jsonl")):
            if path.stem not in {"full", "lmcache", "cacheblend", "doccache"}:
                continue
            request_file = folder / f"{path.stem}-requests.jsonl"
            request_groups = defaultdict(list)
            if request_file.exists():
                for row in read_rows(request_file):
                    request_groups[row["repeat_target"], row["sessions"]].append(row)
            rounds = defaultdict(list)
            for row in read_rows(path):
                rounds[row["repeat_target"], row["sessions"]].append(row)
            for (rate, concurrency), rows in sorted(rounds.items()):
                requests = request_groups[rate, concurrency]
                actual_hits = values(rows, "doc_hit_rate")
                output.append({
                    "run": folder.name, "status": status(root, folder.name), "strategy": path.stem,
                    "target_hit_pct": rate, "concurrency": concurrency, "complete_rounds": len(rows),
                    "completed_requests": sum(row["requests"] for row in rows),
                    "finished_128_tokens": sum(row.get("finished_128_tokens", 0) for row in rows),
                    "actual_doc_hit_pct": 100 * mean(actual_hits) if actual_hits else None,
                    "rps_median_round": median(values(rows, "requests_per_s")),
                    "ttft_p50_ms": percent(values(requests, "ttft_ms"), 0.5),
                    "ttft_p95_ms": percent(values(requests, "ttft_ms"), 0.95),
                    "queue_p95_ms": percent(values(requests, "queue_ms"), 0.95),
                    "board_peak_pct": max(values(rows, "gpu_peak_occupancy_pct"), default=None),
                    "cpu_kv_gib": rows[0].get("configured_cpu_kv_gib"),
                    "em_pct": 100 * mean(values(rows, "em")), "f1_pct": 100 * mean(values(rows, "f1")),
                })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--sessions-dir", type=Path, help="Results of A2/A3 if stored separately")
    args = parser.parse_args()
    sessions_dir = args.sessions_dir or args.run_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "single_request_summary.csv", summarize_single(args.run_dir))
    write_table(args.output_dir / "session_summary.csv", summarize_sessions(sessions_dir))
    layer_path = args.run_dir / "D" / "layer_checks.json"
    if layer_path.exists():
        checked = json.loads(layer_path.read_text(encoding="utf-8"))
        layers = []
        for layer, metrics in checked.items():
            row = {"layer": int(layer)}
            for name, result in metrics.items():
                if isinstance(result, dict):
                    row.update({f"{name}_{key}": value for key, value in result.items()})
                else:
                    row[name] = result
            layers.append(row)
        write_table(args.output_dir / "attention_checks.csv", sorted(layers, key=lambda row: row["layer"]))
    stages = {"A1": 120, "D": 80, "E": 15, "F": 100}
    audit = []
    for task, count in stages.items():
        path = args.run_dir / task / "rows.jsonl"
        observed = len(read_rows(path)) if path.exists() else 0
        audit.append(dict(task=task, status=status(args.run_dir, task), expected=count, observed=observed, counts_match=observed == count))
    for phase, expected in (("A2", 9), ("A3", 6)):
        for strategy in ("full", "lmcache", "cacheblend", "doccache"):
            task = f"{phase}_{strategy}"
            path = sessions_dir / task / f"{strategy}.jsonl"
            observed = len(read_rows(path)) if path.exists() else 0
            audit.append(dict(task=task, status=status(sessions_dir, task), expected=expected, observed=observed, counts_match=observed == expected))
    write_table(args.output_dir / "stage_audit.csv", audit)


if __name__ == "__main__":
    main()
