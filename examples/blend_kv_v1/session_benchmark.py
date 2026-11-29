# SPDX-License-Identifier: Apache-2.0
"""Closed-loop multi-session RAG benchmark for the vLLM V1 engine."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean, median, quantiles
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import logging
import threading

from eval_utils import exact_match, f1_score

STRATEGIES = ("full", "lmcache", "cacheblend", "doccache")
SESSIONS = (1, 2, 4, 8, 16)
RATES = (20, 50, 80)
SEPARATOR = " # # "


def trace(size, rate, distribution, seed):
    """Construct a trace with a fixed number of repeated document occurrences."""
    rng = random.Random(seed)
    counts = [2 + i % 4 for i in range(size)]
    rng.shuffle(counts)
    remaining_slots = sum(counts)
    remaining_new = round(remaining_slots * (1 - rate / 100))
    if remaining_new < max(counts):
        raise ValueError("Too few unique documents for this trace")
    known = []
    rows = []
    for count in counts:
        after = remaining_slots - count
        lower = max(0, count - len(known), remaining_new - after)
        upper = min(count, remaining_new)
        wanted = round(count * remaining_new / remaining_slots)
        new_count = min(upper, max(lower, wanted))
        if lower > upper:
            raise ValueError("Unable to honor the requested repeat rate")
        pool, picks = list(known), []
        for _ in range(count - new_count):
            if distribution == "zipf":
                doc = rng.choices(pool, [1 / (value + 1) for value in pool])[0]
            else:
                doc = rng.choice(pool)
            picks.append(doc)
            pool.remove(doc)
        created = list(range(len(known), len(known) + new_count))
        known.extend(created)
        docs = picks + created
        rng.shuffle(docs)
        rows.append(docs)
        remaining_slots = after
        remaining_new -= new_count
    assert not remaining_new
    return rows


def encode_requests(tokenizer, layout, doc_tokens):
    nouns = ("amber", "cobalt", "crimson", "jade", "ivory", "silver", "violet", "bronze")
    filler = (
        " The document was reviewed on the regular schedule. Its reference pages "
        "describe the filing process, reporting periods, and general administrative procedures."
    )
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    sep = tokenizer.encode(SEPARATOR)[1:]
    prefix = tokenizer.encode(
        "[INST] Use the reference records below. Return only the requested code word.",
        add_special_tokens=True,
    )
    background = encode(filler * (doc_tokens // 8 + 1))
    documents = {}
    for key in sorted({key for ids in layout for key in ids}):
        value = nouns[(key * 13 + key // 7) % len(nouns)]
        title = f"Archive record AX-{key:05d}."
        evidence = encode(f" The verified registry code for AX-{key:05d} is {value}.")
        start = encode(f"\n{title}\n")
        remaining = doc_tokens - len(start) - len(evidence)
        offset = remaining // 3
        ids = start + background[:offset] + evidence + background[offset:remaining]
        assert len(ids) == doc_tokens
        documents[key] = (ids, value)

    for idx, doc_ids in enumerate(layout):
        tokens, spans = list(prefix), []
        for key in doc_ids:
            ids, _ = documents[key]
            tokens.extend(sep)
            start = len(tokens)
            tokens.extend(ids)
            spans.append({"document_id": str(key), "start": start, "end": len(tokens)})
        tokens.extend(sep)
        target = doc_ids[idx % len(doc_ids)]
        tokens.extend(encode(
            f"\nWhat is the registry code for AX-{target:05d}? [/INST] "
            f"The registry code for AX-{target:05d} is"
        ))
        yield dict(index=idx, documents=doc_ids, spans=spans, tokens=tokens, gold=documents[target][1])


class CacheLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.documents = defaultdict(list)
        self.blends = {}

    def emit(self, record):
        if record.msg.startswith("DocCache req=%s key="):
            req, key, hit, read, prefill, write = record.args
            self.documents[req].append(dict(key=key, hit=hit, read_ms=read, prefill_ms=prefill, write_ms=write))
        elif record.msg.startswith("DocCache req=%s spans="):
            req, spans, unique, blend, selected = record.args
            self.blends[req] = dict(blend_ms=blend, selected_tokens=selected)


def counters(device):
    import resource

    io = {
        name.rstrip(":"): int(value)
        for name, value in (row.split() for row in Path("/proc/self/io").read_text().splitlines())
    }
    usage = resource.getrusage(resource.RUSAGE_SELF)
    block = Path(f"/sys/block/{device}/stat")
    raw = list(map(int, block.read_text().split())) if block.exists() else []
    ret = {
        "process_read_bytes": io["read_bytes"],
        "process_write_bytes": io["write_bytes"],
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "major_faults": usage.ru_majflt,
    }
    if raw:
        ret.update(
            device_reads=raw[0], device_read_bytes=raw[2] * 512, device_read_ms=raw[3],
            device_writes=raw[4], device_write_bytes=raw[6] * 512, device_write_ms=raw[7],
        )
    return ret


class Resources:
    """Sample GPU and process RSS during the run; the subprocess is scoped to it."""

    def __init__(self):
        self.samples = []
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [
                "nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits", "-lms", "500",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )

        def read():
            for line in self.process.stdout:
                fields = line.strip().split(",")
                if len(fields) == 2 and all(field.strip().isdigit() for field in fields):
                    stat = Path("/proc/self/statm").read_text().split()
                    self.samples.append((
                        perf_counter(), int(fields[0]), int(fields[1]),
                        int(stat[1]) * os.sysconf("SC_PAGE_SIZE"),
                    ))

        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        return self.samples

    def __exit__(self, *unused):
        self.process.terminate()
        self.process.wait(timeout=10)
        self.reader.join(timeout=10)


def percentile(values, p95=True):
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[94] if p95 else median(values)


@contextmanager
def profile_kv_copies(enabled, kv_width):
    if not enabled:
        yield {}
        return
    import torch

    events, results = [], {}
    original = torch.Tensor.copy_

    def copy(dst, src, *args, **kwargs):
        if not (dst.is_cuda and src.device.type == "cpu" and src.ndim == 2 and src.size(1) == kv_width):
            return original(dst, src, *args, **kwargs)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        value = original(dst, src, *args, **kwargs)
        end.record()
        events.append((begin, end, src.nbytes))
        return value

    with patch.object(torch.Tensor, "copy_", copy):
        yield results
    torch.cuda.synchronize()
    results.update(
        explicit_kv_h2d_ms=sum(a.elapsed_time(b) for a, b, _ in events),
        explicit_kv_h2d_bytes=sum(size for _, _, size in events),
        explicit_kv_h2d_copies=len(events),
    )


def run_sessions(engine, inputs, concurrency, strategy, max_tokens, scope, session_quota=0):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    processor = engine.output_processor
    finish = processor._update_stats_from_finished
    active, complete = {}, []
    pending = iter(inputs)
    started = perf_counter()
    slices = []
    max_active = 0
    cross_session = 0
    prior_sessions = defaultdict(set)
    submissions = Counter()

    def send(session):
        nonlocal cross_session, max_active
        if session_quota and submissions[session] >= session_quota:
            return
        item = next(pending, None)
        if item is None:
            return
        request_id = f"{scope}-{item['index']}"
        row = dict(
            index=item["index"], session=session, request_id=request_id, gold=item["gold"],
            docs=item["documents"], submit=perf_counter(), tokens=[], text="", first=None,
            prompt_tokens=len(item["tokens"]),
        )
        for key in row["docs"]:
            cross_session += any(other != session for other in prior_sessions[key])
            prior_sessions[key].add(session)
        active[request_id] = row
        submissions[session] += 1
        max_active = max(max_active, len(active))
        extra = None
        if strategy == "doccache":
            extra = {"kv_transfer_params": {"lmcache_documents": item["spans"]}}
        engine.add_request(
            request_id,
            {"prompt_token_ids": item["tokens"]},
            SamplingParams(
                temperature=0, max_tokens=max_tokens, stop=["\n", "."],
                output_kind=RequestOutputKind.DELTA, extra_args=extra,
            ),
        )

    def capture(state, reason, iteration):
        if iteration is not None:
            stats = state.stats
            row = active[state.request_id]
            row["queue_ms"] = (stats.scheduled_ts - stats.queued_ts) * 1000
            row["prefill_ms"] = (stats.first_token_ts - stats.scheduled_ts) * 1000
        return finish(state, reason, iteration)

    with patch.object(processor, "_update_stats_from_finished", capture):
        for slot in range(concurrency):
            send(slot)
        while active:
            step_started = perf_counter()
            depth = len(active)
            outputs = engine.step()
            finished = perf_counter()
            slices.append((depth, finished - step_started))
            for output in outputs:
                row = active[output.request_id]
                data = output.outputs[0]
                if data.token_ids and row["first"] is None:
                    row["first"] = finished
                row["tokens"].extend(data.token_ids)
                row["text"] += data.text
                row["cached_prefix_tokens"] = getattr(output, "num_cached_tokens", None)
                if output.finished:
                    del active[output.request_id]
                    row["end"] = finished
                    complete.append(row)
                    send(row["session"])

    elapsed = perf_counter() - started
    assert len(complete) == len(inputs)
    assert max_active == min(concurrency, len(inputs))
    if session_quota:
        assert list(submissions.values()) == [session_quota] * concurrency
    for row in complete:
        row["ttft_ms"] = 1000 * (row["first"] - row["submit"]) if row["first"] else None
        row["e2e_ms"] = 1000 * (row["end"] - row["submit"])
        row["completion_ms"] = 1000 * (row["end"] - started)
        row["em"] = exact_match(row["text"], row["gold"])
        row["f1"] = f1_score(row["text"], row["gold"])
    depth_time = sum(time for _, time in slices)
    return complete, {
        "seconds": elapsed, "max_inflight": max_active,
        "avg_inflight_during_steps": sum(n * seconds for n, seconds in slices) / depth_time,
        "cross_session_repeat_rate": cross_session / sum(len(r["docs"]) for r in complete),
    }


def configure(args):
    os.environ.update(
        VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1",
        VLLM_ATTENTION_BACKEND="FLASH_ATTN", LMCACHE_TRACK_USAGE="false",
        LMCACHE_LOG_LEVEL="WARNING",
        LMCACHE_LOCAL_CPU="true", LMCACHE_MAX_LOCAL_CPU_SIZE=str(args.cpu_gb),
        LMCACHE_BLEND_SPECIAL_STR=SEPARATOR, LMCACHE_BLEND_RECOMPUTE_RATIO=str(args.ratio / 100),
        LMCACHE_ENABLE_BLENDING=str(args.strategy in ("cacheblend", "doccache")).lower(),
        LMCACHE_USE_LAYERWISE=str(args.strategy in ("cacheblend", "doccache")).lower(),
        LMCACHE_DOCUMENT_KV_HASH_WORKERS="1", LMCACHE_DOCUMENT_KV_LOAD_WORKERS="1",
        LMCACHE_DOCUMENT_KV_OVERLAP_PREFILL="0",
    )
    if args.strategy == "doccache":
        os.environ.update(
            LMCACHE_DOCUMENT_KV_DIR=str(args.ssd.resolve()),
            LMCACHE_DOCUMENT_KV_MODEL_VERSION="mistral-v0.2-session-experiment",
            LMCACHE_FORCE_SKIP_SAVE="1",
        )
    else:
        os.environ.pop("LMCACHE_DOCUMENT_KV_DIR", None)
        os.environ.pop("LMCACHE_FORCE_SKIP_SAVE", None)


def benchmark(args):
    configure(args)
    import torch
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder

    args.output.mkdir(parents=True, exist_ok=True)
    args.ssd.mkdir(parents=True, exist_ok=True)
    options = {}
    if args.strategy != "full":
        options["kv_transfer_config"] = KVTransferConfig(
            kv_connector="LMCacheConnectorV1", kv_role="kv_both"
        )
        if args.strategy in ("cacheblend", "doccache"):
            options["worker_cls"] = "lmcache.integration.vllm.document_kv_worker.DocumentKVWorker"
    llm = LLM(
        model=args.model, max_model_len=max(4096, args.doc_tokens * 5 + 256),
        max_num_batched_tokens=8192, max_num_seqs=16, disable_log_stats=False,
        enforce_eager=True, enable_prefix_caching=False, gpu_memory_utilization=0.8,
        **options,
    )
    try:
        llm.generate(["Warm CUDA kernels."], SamplingParams(max_tokens=1), use_tqdm=False)
        engine = llm.llm_engine
        # vLLM 0.10's aggregate logger expects scheduler stats even on
        # chunked-prefill steps with no output. Keep request stats enabled.
        engine.stat_logger = None
        connector = get_kv_transfer_group()._lmcache_engine if args.strategy != "full" else None
        store = connector.document_kv_store if args.strategy == "doccache" else None
        bytes_per_token = (
            store.num_layers * 2 * store.kv_heads * store.head_size
            * torch.empty((), dtype=store.dtype).element_size()
            if store else 0
        )
        log = CacheLog()
        cache_logger = logging.getLogger("lmcache.v1.compute.blend.blender")
        cache_logger.handlers.clear()
        cache_logger.addHandler(log)
        cache_logger.setLevel(logging.INFO)
        settings = [
            (distribution, rate, state, concurrency, repeat)
            for distribution in args.distributions for rate in args.rates
            for state in args.states for concurrency in args.sessions for repeat in range(args.repeats)
            if not args.core_matrix or distribution == "zipf" or state == "warm" or rate == 50
            if not args.skip_uniform_50 or (distribution, rate) != ("uniform", 50)
        ]
        random.Random(args.seed).shuffle(settings)
        with (
            (args.output / f"{args.strategy}.jsonl").open("w", encoding="utf8") as summaries,
            (args.output / f"{args.strategy}-requests.jsonl").open("w", encoding="utf8") as requests,
        ):
            for trial, (distribution, rate, state, concurrency, repeat) in enumerate(settings):
                scope = f"{args.strategy}-{trial}"
                count = args.requests_per_session * concurrency if args.requests_per_session else args.requests
                layout = trace(count, rate, distribution, args.seed + repeat)
                workload = list(encode_requests(llm.get_tokenizer(), layout, args.doc_tokens))
                size = sum(len(item) for item in layout)
                unique = len({doc for item in layout for doc in item})
                if store:
                    cache_bytes = unique * args.doc_tokens * bytes_per_token
                    if cache_bytes * 1.05 > shutil.disk_usage(args.ssd).free:
                        raise ValueError(
                            f"Trial requires at least {cache_bytes / 2**30:.2f} GiB "
                            "before file overhead, which exceeds the available SSD budget"
                        )
                trace_path = args.output / f"trace-{distribution}-{rate}-{repeat}-{count}.json"
                if not trace_path.exists():
                    trace_path.write_text(json.dumps(workload), encoding="utf8")
                with TemporaryDirectory(prefix="session-kv-", dir=args.ssd) as namespace:
                    if store:
                        store.directory = Path(namespace)
                    elif connector:
                        connector.lmcache_engine.clear()
                    prewarm_stats, prewarm = None, []
                    if state == "warm" and args.strategy != "full":
                        prewarm = workload if args.prewarm_all else workload[: min(4, len(workload) // 4)]
                        _, prewarm_stats = run_sessions(
                            engine, prewarm, 1, args.strategy, args.max_new_tokens, scope + "-warm"
                        )
                        if store and args.evict_prewarmed_pages:
                            for path in store.directory.glob("*.pt"):
                                with path.open("rb") as file:
                                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    log.documents.clear()
                    log.blends.clear()
                    torch.cuda.reset_peak_memory_stats()
                    cpu_before = counters(args.device)
                    with (
                        Resources() as samples,
                        profile_kv_copies(args.profile_h2d and store is not None,
                                          store.kv_heads * store.head_size if store else 0) as h2d,
                    ):
                        rows, row_stats = run_sessions(
                            engine, workload, concurrency, args.strategy, args.max_new_tokens,
                            scope, args.requests_per_session,
                        )
                    cpu_after = counters(args.device)
                    hits, builds = 0, Counter()
                    first_wave_builds = Counter()
                    state_stats = {
                        "distribution": distribution, "repeat_target": rate,
                        "cache_state": state, "sessions": concurrency, "repeat": repeat,
                        "strategy": args.strategy, "ratio": args.ratio, "requests": len(rows),
                        "eviction_requested": bool(args.evict_prewarmed_pages and prewarm and store),
                        "doc_tokens": args.doc_tokens, "unique_documents": unique,
                        "realized_repeat_rate": (size - unique) / size,
                    }
                    for row in rows:
                        req = row["request_id"]
                        row["document_events"] = log.documents.get(req, [])
                        row.update(log.blends.get(req, {}))
                        if store:
                            assert len(row["document_events"]) == len(row["docs"])
                        for doc in row["document_events"]:
                            if doc["hit"]:
                                hits += 1
                            else:
                                builds[doc["key"]] += 1
                                if row["index"] < concurrency:
                                    first_wave_builds[doc["key"]] += 1
                        requests.write(json.dumps(dict(row, **state_stats)) + "\n")
                    requests.flush()
                    delta = {key: cpu_after[key] - val for key, val in cpu_before.items()}
                    elapsed = row_stats["seconds"]
                    output_tokens = sum(len(row["tokens"]) for row in rows)
                    first_wave = [key for item in layout[:concurrency] for key in item]
                    prefix_counts = [row["cached_prefix_tokens"] for row in rows]
                    summary = dict(
                        **state_stats, **row_stats, **delta, **h2d,
                        requests_per_s=len(rows) / elapsed, output_tokens_per_s=output_tokens / elapsed,
                        output_tokens=output_tokens, em=mean(row["em"] for row in rows),
                        f1=mean(row["f1"] for row in rows),
                        doc_hit_rate=hits / size if store else None,
                        independent_prefills=sum(builds.values()) if store else None,
                        duplicate_prefills=sum(n - 1 for n in builds.values()) if store else None,
                        first_wave_repeated_docs=len(first_wave) - len(set(first_wave)),
                        first_wave_duplicate_prefills=sum(n - 1 for n in first_wave_builds.values()) if store else None,
                        logical_kv_read_bytes=hits * args.doc_tokens * bytes_per_token if store else None,
                        logical_kv_write_bytes=sum(builds.values()) * args.doc_tokens * bytes_per_token if store else None,
                        logical_kv_h2d_bytes=size * args.doc_tokens * bytes_per_token if store else None,
                        input_prompt_tokens_per_s=sum(row["prompt_tokens"] for row in rows) / elapsed,
                        native_prefill_tokens_per_s=(
                            sum(row["prompt_tokens"] - n for row, n in zip(rows, prefix_counts, strict=True)) / elapsed
                            if all(n is not None for n in prefix_counts) else None
                        ),
                        independent_prefill_tokens_per_s=sum(builds.values()) * args.doc_tokens / elapsed if store else None,
                        prewarm_requests=len(prewarm), prewarm_seconds=prewarm_stats["seconds"] if prewarm_stats else 0,
                        zero_output_requests=sum(not row["tokens"] for row in rows),
                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        gpu_utilization_pct=mean(sample[1] for sample in samples) if samples else None,
                        gpu_peak_mib=max((sample[2] for sample in samples), default=None),
                        rss_peak_bytes=max((sample[3] for sample in samples), default=None),
                        resource_samples=samples,
                    )
                    for metric in ("ttft_ms", "e2e_ms", "queue_ms", "prefill_ms"):
                        values = [row[metric] for row in rows if row.get(metric) is not None]
                        if values:
                            summary[f"{metric}_p50"] = percentile(values, p95=False)
                            summary[f"{metric}_p95"] = percentile(values)
                    summaries.write(json.dumps(summary) + "\n")
                    summaries.flush()
                    print(
                        f"CELL {args.strategy} {distribution} {rate} {state} "
                        f"sessions={concurrency} repeat={repeat} rps={summary['requests_per_s']:.3f}",
                        flush=True,
                    )
    finally:
        if args.strategy != "full":
            LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ssd", type=Path, required=True)
    parser.add_argument("--device", default="md0")
    parser.add_argument("--sessions", type=int, choices=SESSIONS, nargs="+", default=SESSIONS)
    parser.add_argument("--rates", type=int, choices=RATES, nargs="+", default=RATES)
    parser.add_argument("--distributions", choices=("uniform", "zipf"), nargs="+", default=("uniform", "zipf"))
    parser.add_argument("--states", choices=("cold", "warm"), nargs="+", default=("cold", "warm"))
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--requests-per-session", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--doc-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--ratio", type=int, default=100)
    parser.add_argument("--cpu-gb", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--core-matrix", action="store_true")
    parser.add_argument("--skip-uniform-50", action="store_true")
    parser.add_argument("--profile-h2d", action="store_true")
    parser.add_argument("--prewarm-all", action="store_true")
    parser.add_argument("--evict-prewarmed-pages", action="store_true")
    benchmark(parser.parse_args())
