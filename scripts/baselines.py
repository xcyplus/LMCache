"""Run native LMCache/CacheBlend against a frozen tokenized Phase 10A trace."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch


SEPARATOR = " # # "
CHUNK_SIZE = 256


def read_cases(path):
    return json.loads(path.read_text(encoding="utf8")) if path else []


def emit(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def base_row(case, args, index, warmup):
    tokens = case["prompt"]
    documents = case["spans"]
    doc_tokens = sum(span["end"] - span["start"] for span in documents)
    return {
        "experiment_id": args.experiment,
        "run_id": args.output.name,
        "method": args.method,
        "commit_id": args.commit,
        "request_id": f"{args.method}-{index}",
        "sample_id": case["id"],
        "trace_id": case.get("trace_id", args.cohort.stem),
        "scenario": case.get("scenario"),
        "scenario_detail": case.get("scenario_detail"),
        "seed": args.seed,
        "document_ids": [span["document_id"] for span in documents],
        "versions": [span.get("version") for span in documents],
        "prompt_hash": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
        "doc_tokens": doc_tokens,
        "nondoc_tokens": len(tokens) - doc_tokens,
        "input_tokens": len(tokens),
        "ground_truth": case.get("gold"),
        "warmup": warmup,
        "configured_concurrency": 1,
        "active_requests": 1,
    }


def separator_coverage(cases, separator):
    sizes = []
    for case, _ in cases:
        prompt = case["prompt"]
        found = [i for i in range(len(prompt) - len(separator) + 1)
                 if prompt[i:i+len(separator)] == separator]
        starts = [0, *[i + len(separator) for i in found]]
        ends = [*found, len(prompt)]
        segments = set(zip(starts, ends))
        spans = {(span["start"], span["end"]) for span in case["spans"]}
        sizes.append({"sample_id": case["id"], "separator_positions": found,
                      "exact_document_segments": len(segments & spans),
                      "document_count": len(spans)})
    return sizes


def setup(args):
    for setting in ("LMCACHE_CONFIG_FILE", "LMCACHE_DOCUMENT_KV_DIR", "LMCACHE_RAG_DB_PATH",
                    "LMCACHE_FORCE_SKIP_SAVE", "LMCACHE_LOCAL_DISK", "LMCACHE_REMOTE_URL"):
        os.environ.pop(setting, None)
    os.environ.update(
        VLLM_USE_V1="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_ATTENTION_BACKEND="FLASH_ATTN",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LMCACHE_USE_EXPERIMENTAL="true",
        LMCACHE_TRACK_USAGE="false",
        LMCACHE_LOG_LEVEL="INFO",
        LMCACHE_CHUNK_SIZE=str(CHUNK_SIZE),
        LMCACHE_LOCAL_CPU="true",
        LMCACHE_MAX_LOCAL_CPU_SIZE=str(args.cpu_gib),
        LMCACHE_SAVE_UNFULL_CHUNK="true",
        LMCACHE_BLEND_SPECIAL_STR=SEPARATOR,
        LMCACHE_BLEND_RECOMPUTE_RATIO="0.15",
        LMCACHE_ENABLE_BLENDING=str(args.method == "M2").lower(),
        LMCACHE_USE_LAYERWISE=str(args.method == "M2").lower(),
    )


def run_requests(llm, args, cases, stream):
    import torch
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from lmcache.v1.cache_engine import LMCacheEngine

    engine = llm.llm_engine
    engine.stat_logger = None
    processor = engine.output_processor
    original_output = processor.process_outputs
    original_finished = processor._update_stats_from_finished
    original_retrieve = LMCacheEngine.retrieve
    metrics = {}
    engine_ttft = []
    params = SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=True,
                            seed=args.seed, output_kind=RequestOutputKind.DELTA)
    warm = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, seed=args.seed)

    def observe_output(*pos, **kwargs):
        result = original_output(*pos, **kwargs)
        stats = kwargs.get("iteration_stats")
        if stats is not None:
            engine_ttft.extend(stats.time_to_first_tokens_iter)
        return result

    def observe_finished(state, reason, iteration):
        if state.stats is not None:
            stats = state.stats
            metrics["queue_ms"] = 1000 * (stats.scheduled_ts - stats.queued_ts)
            metrics["prefill_ms"] = 1000 * (stats.first_token_ts - stats.scheduled_ts)
        return original_finished(state, reason, iteration)

    def observe_retrieve(instance, *pos, **kwargs):
        start = time.perf_counter()
        mask = original_retrieve(instance, *pos, **kwargs)
        metrics["kv_retrieve_host_ms"] = metrics.get("kv_retrieve_host_ms", 0.0) + 1000 * (time.perf_counter() - start)
        metrics["prefix_retrieved_tokens"] = metrics.get("prefix_retrieved_tokens", 0) + int(mask.sum().item())
        return mask

    failure = None
    formal_start = None
    formal_count = 0
    with (patch.object(processor, "process_outputs", observe_output),
          patch.object(processor, "_update_stats_from_finished", observe_finished),
          patch.object(LMCacheEngine, "retrieve", observe_retrieve)):
        for index, (case, warmup) in enumerate(cases):
            row = base_row(case, args, index, warmup)
            if failure:
                emit(stream, dict(row, status="blocked", error_reason=failure))
                continue
            if not warmup and formal_start is None:
                formal_start = time.perf_counter()
            metrics.clear()
            engine_ttft.clear()
            torch.cuda.reset_peak_memory_stats()
            output_ids, pieces = [], []
            first = None
            started = time.perf_counter()
            try:
                engine.add_request(row["request_id"], {"prompt_token_ids": case["prompt"]},
                                   warm if warmup else params)
                done = False
                while not done:
                    outputs = engine.step()
                    for output in outputs:
                        if output.request_id != row["request_id"]:
                            raise RuntimeError(f"Unexpected output for {output.request_id}")
                        chunk = output.outputs[0]
                        if chunk.token_ids:
                            if first is None:
                                first = time.perf_counter()
                            if warmup:
                                output_ids = list(chunk.token_ids)
                                pieces = [chunk.text]
                            else:
                                output_ids.extend(chunk.token_ids)
                                pieces.append(chunk.text)
                        done = output.finished
                    if not done and not engine.has_unfinished_requests():
                        raise RuntimeError("Engine retired request without a finished output")
                finish = time.perf_counter()
                expected = 1 if warmup else args.output_tokens
                if first is None or len(output_ids) != expected:
                    raise RuntimeError(f"Expected {expected} output tokens, received {len(output_ids)}")
                if len(engine_ttft) != 1:
                    raise RuntimeError(f"Expected one engine TTFT, got {engine_ttft}")
                row.update(
                    status="ok", error_reason=None, arrival_ts=started, first_token_ts=first,
                    finish_ts=finish, ttft_ms=1000*(first-started), engine_ttft_ms=1000*engine_ttft[0],
                    ttft_boundary="in_process_delta_stream", e2e_ms=1000*(finish-started),
                    tpot_ms=1000*(finish-first)/(len(output_ids)-1) if len(output_ids) > 1 else None,
                    output_tokens=len(output_ids), output_token_ids=output_ids,
                    prediction="".join(pieces), doc_hit_tokens=0 if args.method == "M1" else None,
                    physical_ssd_tokens=0, ssd_read_bytes=0,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                )
                if args.method == "M1":
                    # vLLM computes the final prompt token even on a full-prompt external hit.
                    row["prefix_hit_tokens"] = min(len(case["prompt"]) - 1,
                                                    metrics.get("prefix_retrieved_tokens", 0))
                row.update(metrics)
                formal_count += not warmup
            except Exception as error:
                failed = time.perf_counter()
                row.update(status="failed", error_reason=f"{type(error).__name__}: {error}",
                           arrival_ts=started, first_token_ts=first, finish_ts=failed,
                           ttft_ms=1000*(first-started) if first is not None else None,
                           e2e_ms=1000*(failed-started), output_tokens=len(output_ids),
                           output_token_ids=output_ids, prediction="".join(pieces))
                failure = f"Stopped after {row['request_id']}: {row['error_reason']}"
                traceback.print_exc()
            emit(stream, row)
            print(row["status"].upper(), row["request_id"], row["sample_id"],
                  f"prefix={row.get('prefix_hit_tokens')}", flush=True)
    throughput = {"formal_success": formal_count,
                  "wall_seconds": time.perf_counter()-formal_start if formal_start is not None else 0}
    throughput["requests_per_second"] = (formal_count / throughput["wall_seconds"]
                                         if throughput["wall_seconds"] > 0 else None)
    (args.output / "throughput.json").write_text(json.dumps(throughput, indent=2), encoding="utf8")
    return 1 if failure else 0


def main(args):
    args.output.mkdir(parents=True)
    setup(args)
    cases = [(case, True) for case in read_cases(args.warm_cohort)]
    cases.extend((case, i < args.skip) for i, case in enumerate(read_cases(args.cohort)))
    if not cases:
        raise ValueError("Empty cohort")
    config = dict(method=args.method, cohort=str(args.cohort), warm_cohort=str(args.warm_cohort),
                  model=args.model, commit=args.commit, chunk_size=CHUNK_SIZE, dtype=args.dtype,
                  gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
                  max_model_len=16384, max_num_batched_tokens=16384, cpu_kv_gib=args.cpu_gib,
                  vllm_prefix_cache=False, cache_backend="LMCache local CPU",
                  output_tokens=args.output_tokens,  ignore_eos=True, seed=args.seed,
                  ttft_boundary="same-process EngineCore streaming RequestOutputKind.DELTA")
    with (args.output / "rows.jsonl").open("w", encoding="utf8") as stream:
        if args.method == "M2":
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            separator = tokenizer.encode(SEPARATOR)[1:]
            coverage = separator_coverage(cases, separator)
            config.update(native_separator=SEPARATOR, native_separator_ids=separator,
                          native_segment_audit=coverage)
            if not separator or any(row["exact_document_segments"] != row["document_count"] for row in coverage):
                reason = ("Native CacheBlend SegmentTokenDatabase does not recover the three document "
                          "spans from the unchanged frozen prompt with its configured separator; "
                          "a comparable native M2 measurement would require a different prompt protocol.")
                config.update(status="blocked", error_reason=reason)
                (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
                for index, (case, warmup) in enumerate(cases):
                    emit(stream, dict(base_row(case, args, index, warmup), status="blocked", error_reason=reason))
                print("BLOCKED", reason, flush=True)
                return 0
        import torch
        import vllm
        from vllm import LLM
        from vllm.config import KVTransferConfig
        from lmcache.integration.vllm.utils import ENGINE_NAME
        from lmcache.v1.cache_engine import LMCacheEngineBuilder

        config.update(status="started", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      vllm=vllm.__version__)
        (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
        kwargs = {"worker_cls": "lmcache.integration.vllm.document_kv_worker.DocumentKVWorker"} if args.method == "M2" else {}
        try:
            try:
                llm = LLM(model=args.model, dtype=args.dtype, max_model_len=16384, max_num_batched_tokens=16384,
                          max_num_seqs=1, gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=True,
                          enable_prefix_caching=False, disable_log_stats=False, **kwargs,
                          kv_transfer_config=KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both"))
            except Exception as error:
                reason = f"Engine initialization failed: {type(error).__name__}: {error}"
                for index, (case, warmup) in enumerate(cases):
                    emit(stream, dict(base_row(case, args, index, warmup), status="blocked", error_reason=reason))
                traceback.print_exc()
                return 1
            return run_requests(llm, args, cases, stream)
        finally:
            LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["M1", "M2"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--warm-cohort", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip", type=int, default=3)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=312)
    parser.add_argument("--experiment", default="A1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--cpu-gib", type=float, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.63)
    parser.add_argument("--commit", default=os.environ.get("PHASE10_LMCACHE_COMMIT", "99eb7d155eee082419fc5adcf8ec9ec91aa48684"))
    raise SystemExit(main(parser.parse_args()))
