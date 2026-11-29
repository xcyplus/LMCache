# SPDX-License-Identifier: Apache-2.0
"""Run a controlled HotpotQA DocCache recompute sweep on vLLM V1."""

import argparse
from collections import Counter
import json
import logging
import math
import os
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

from eval_utils import exact_match, f1_score, normalize_answer

RATIOS = (0, 5, 10, 15, 20, 30, 50, 75, 100)
GROUPS = ("single", "double", "multi", "interleaved")


def select_rows(raw):
    selected = []
    for row in raw:
        support = list(dict.fromkeys(title for title, _ in row["supporting_facts"]))
        titles = {title for title, _ in row["context"]}
        if (
            row["type"] == "bridge"
            and len(support) == 2
            and set(support) <= titles
            and normalize_answer(row["answer"]) not in ("yes", "no", "")
        ):
            selected.append((row, support))
    return selected


def make_workloads(raw, tokenizer, count, seed):
    rng = random.Random(seed)
    rows = rng.sample(select_rows(raw), count)
    held_out = {row["_id"] for row, _ in rows}
    background = [
        (title, sentences)
        for row in raw
        if row["_id"] not in held_out
        for title, sentences in row["context"]
        if sentences
    ]
    rng.shuffle(background)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def paragraph(title, sentences):
        return encode(f"\n{title}\n" + " ".join(sentences) + "\n")

    for index, (row, support) in enumerate(rows):
        question, answer = row["question"], row["answer"]
        context = dict(row["context"])
        supporting_facts = {tuple(fact) for fact in row["supporting_facts"]}
        qid = row["_id"]
        distractors = [
            (title, text) for title, text in context.items() if title not in support
        ]
        cursor = 0
        layouts = (
            ("single", 1, (512, 768, 1024)[index % 3]),
            ("double", 2, (512, 1024, 2048)[index % 3]),
            ("multi", (3, 4, 5)[index % 3], (4096, 1536, 1024)[index % 3]),
        )
        for group, n_docs, length in layouts:
            docs = []
            candidates = distractors + background
            for doc_index in range(n_docs):
                evidence, fact_spans = [], []
                if n_docs == 1:
                    evidence_titles = support
                elif doc_index < len(support):
                    evidence_titles = [support[doc_index]]
                else:
                    evidence_titles = []
                for title in evidence_titles:
                    evidence.extend(encode(f"\n{title}\n"))
                    for sentence_index, sentence in enumerate(context[title]):
                        start = len(evidence)
                        evidence.extend(encode(" " + sentence))
                        if (title, sentence_index) in supporting_facts:
                            fact_spans.append((start, len(evidence)))
                if len(evidence) > length:
                    raise ValueError(f"Evidence exceeds document target for {qid}")
                padding = []
                while len(padding) < length - len(evidence):
                    title, sentences = candidates[cursor % len(candidates)]
                    cursor += 1
                    if title not in support:
                        padding.extend(paragraph(title, sentences))
                padding = padding[: length - len(evidence)]
                insert = len(padding) * ((index + doc_index) % 3 + 1) // 4
                ids = padding[:insert] + evidence + padding[insert:]
                docs.append((f"hotpot:{qid}:{group}:{doc_index}", ids, [
                    (insert + start, insert + end) for start, end in fact_spans
                ]))

            variants = [(group, docs)]
            if group == "multi":
                variants.append(("interleaved", list(reversed(docs))))
            for label, ordered in variants:
                tokens = tokenizer.encode(
                    "[INST] Answer the question from the reference documents. "
                    "Give only the short answer.\nReferences:\n",
                    add_special_tokens=True,
                )
                spans, evidence_spans = [], []
                for number, (doc_id, ids, fact_spans) in enumerate(ordered, start=1):
                    before = f"\nReference {number}:\n"
                    if label == "interleaved":
                        before += (
                            "The previous reference has ended. Continue reading "
                            f"with the question in mind: {question}\n"
                        )
                    tokens.extend(encode(before))
                    start = len(tokens)
                    tokens.extend(ids)
                    spans.append({"document_id": doc_id, "start": start, "end": len(tokens)})
                    evidence_spans.extend((start + lo, start + hi) for lo, hi in fact_spans)
                tokens.extend(encode(f"\nQuestion: {question}\nAnswer only with the answer. [/INST]"))
                yield {
                    "id": f"{qid}:{label}",
                    "group": label,
                    "gold": answer,
                    "question": question,
                    "support_ids": [doc[0] for doc in docs[: len(support)]],
                    "evidence_spans": evidence_spans,
                    "spans": spans,
                    "prompt": tokens,
                }

    tokens = tokenizer.encode("References:\n", add_special_tokens=True)
    spans = []
    docs = (
        "Atlas is covered by the Birch guide.",
        "The Birch guide lists the city of Kyoto and Kiyomizu-dera temple.",
        "The Cedar guide is about Paris and the Eiffel Tower.",
    )
    for i, doc in enumerate(docs):
        start = len(tokens)
        tokens.extend(encode(doc))
        spans.append({"document_id": f"kyoto:{i}", "start": start, "end": len(tokens)})
        tokens.extend(encode("\nEnd of reference. Next reference:\n"))
    question = "Which city and landmark does Atlas refer to?"
    tokens.extend(encode(f"\nQuestion: {question} Answer only with the city and landmark.\nAnswer:"))
    yield {
        "id": "kyoto-phase2",
        "group": "diagnostic",
        "gold": "Kyoto, Kiyomizu-dera temple",
        "question": question,
        "support_ids": ["kyoto:0", "kyoto:1"],
        "evidence_spans": [(span["start"], span["end"]) for span in spans[:2]],
        "spans": spans,
        "prompt": tokens,
    }


class BlendLog(logging.Handler):
    def reset(self):
        self.docs = []
        self.blend_ms = None
        self.selected_tokens = None

    def emit(self, record):
        if record.msg.startswith("DocCache req=%s key="):
            _, key, hit, read, prefill, write = record.args
            self.docs.append(
                dict(key=key, hit=hit, read_ms=read, prefill_ms=prefill, write_ms=write)
            )
        elif record.msg.startswith("DocCache req=%s spans="):
            _, _, _, self.blend_ms, self.selected_tokens = record.args


def run(args):
    os.environ.update(
        VLLM_USE_V1="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_ATTENTION_BACKEND="FLASH_ATTN",
        LMCACHE_ENABLE_BLENDING="true",
        LMCACHE_USE_LAYERWISE="true",
        LMCACHE_MAX_LOCAL_CPU_SIZE="0.1",
        LMCACHE_FORCE_SKIP_SAVE="1",
        LMCACHE_TRACK_USAGE="false",
        LMCACHE_DOCUMENT_KV_DIR=str(args.ssd.resolve()),
        LMCACHE_DOCUMENT_KV_MODEL_VERSION=args.model_version,
    )
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.compute.blend import LMCBlenderBuilder

    args.output.mkdir(parents=True, exist_ok=False)
    llm = LLM(
        model=args.model,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.8,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
        worker_cls="lmcache.integration.vllm.document_kv_worker.DocumentKVWorker",
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheConnectorV1", kv_role="kv_both"
        ),
    )
    try:
        llm.generate(["Warm up."], SamplingParams(max_tokens=1), use_tqdm=False)
        workloads = list(
            make_workloads(
                json.loads(args.data.read_text(encoding="utf8")),
                llm.get_tokenizer(),
                args.cases,
                args.seed,
            )
        )
        if args.only_case:
            workloads = [case for case in workloads if case["id"] == args.only_case]
            if not workloads:
                raise ValueError(f"Unknown workload {args.only_case}")
        checksum_cases = getattr(args, "checksum_cases", None)
        if checksum_cases:
            workloads = [case for case in workloads if case["id"] in checksum_cases]
            if len(workloads) != len(set(checksum_cases)):
                raise ValueError("Unknown checksum workload")
        store = (
            get_kv_transfer_group()._lmcache_engine.document_kv_store
            if checksum_cases else None
        )
        (args.output / "workloads.json").write_text(json.dumps(workloads), encoding="utf8")
        (args.output / "run.json").write_text(
            json.dumps({
                "model": args.model,
                "model_version": args.model_version,
                "torch": torch.__version__,
                "vllm": vllm.__version__,
                "gpu": torch.cuda.get_device_name(),
                "data": str(args.data),
                "ratios": args.ratios,
                "temperature": 0,
                "max_new_tokens": args.max_new_tokens,
                "logprobs": args.logprobs,
                "checksum_cases": checksum_cases,
                "seed": args.seed,
                "repeats": args.repeats,
            }, indent=2),
            encoding="utf8",
        )
        blender = LMCBlenderBuilder.get(ENGINE_NAME)
        processor = llm.llm_engine.output_processor
        blend_log = BlendLog()
        logger = logging.getLogger("lmcache.v1.compute.blend.blender")
        logger.addHandler(blend_log)
        original_output = processor.process_outputs
        original_qkv = blender.process_qkv
        original_compute = blender.layerwise_model.compute_layer
        ttft, prefill, events = [], [], []
        selected = None
        rope_case = None
        rope_results = []

        def observe_output(*positional, **kwargs):
            result = original_output(*positional, **kwargs)
            stats = kwargs["iteration_stats"]
            ttft.extend(stats.time_to_first_tokens_iter)
            prefill.extend(request.prefill_time for request in stats.finished_requests)
            return result

        def observe_qkv(q, k, v, residual, layer_id, attn_output, attn_metadata):
            nonlocal selected
            if rope_case is not None and layer_id == 0:
                rotary = blender.layerwise_model.vllm_model.model.layers[0].self_attn.rotary_emb
                positions = torch.arange(k.shape[0], device=k.device)
                _, native_k = rotary(positions, q.clone(), k.clone())
                _, wrong_k = rotary(positions + 1, q.clone(), k.clone())
                relocated_k, loaded_v = blender.gpu_connector.get_kv(layer_id)

                def relative_rms(actual, expected):
                    expected = expected.float()
                    return (
                        (actual.float() - expected).square().mean().sqrt()
                        / expected.square().mean().sqrt()
                    ).item()

                for span in rope_case["spans"]:
                    sl = slice(span["start"], span["end"])
                    k_error = relative_rms(relocated_k[sl], native_k[sl])
                    wrong_error = relative_rms(wrong_k[sl], native_k[sl])
                    v_error = relative_rms(loaded_v[sl], v[sl])
                    assert k_error < min(0.03, wrong_error * 0.2) and v_error < 0.03
                    rope_results.append({
                        "document_id": span["document_id"], "start": span["start"],
                        "end": span["end"], "relocated_k_relative_rms": k_error,
                        "shift_by_one_k_relative_rms": wrong_error,
                        "loaded_v_relative_rms": v_error,
                    })
            result = original_qkv(q, k, v, residual, layer_id, attn_output, attn_metadata)
            if (
                blender.document_reuse_mask is not None
                and layer_id in blender.common_metadata.check_layers
            ):
                selected = blender.metadata.imp_indices
            return result

        def measure_compute(tokens, capture_kv=None):
            iterator = original_compute(tokens, capture_kv=capture_kv)
            try:
                if capture_kv is not None or blender.document_reuse_mask is None:
                    yield from iterator
                    return
                for _ in range(blender.num_layers):
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    next(iterator)
                    end.record()
                    events.append((start, end))
                    yield
            finally:
                iterator.close()

        def request(case, strategy, ratio, max_tokens):
            nonlocal selected
            ttft.clear()
            prefill.clear()
            events.clear()
            blend_log.reset()
            selected = None
            params = dict(temperature=0, max_tokens=max_tokens, seed=args.seed)
            if args.logprobs:
                params["logprobs"] = args.logprobs
            if strategy != "full":
                if store is not None:
                    store.verify_checksum = strategy != "blend_no_checksum"
                blender.common_metadata.check_layers[:] = [0 if strategy == "direct" else 1]
                blender.common_metadata.recomp_ratios[:] = [ratio / 100]
                params["extra_args"] = {
                    "kv_transfer_params": {"lmcache_documents": case["spans"]}
                }
            started = perf_counter()
            output = llm.generate(
                [{"prompt_token_ids": case["prompt"]}], SamplingParams(**params),
                use_tqdm=False,
            )[0].outputs[0]
            elapsed_ms = (perf_counter() - started) * 1000
            (ttft_value,), (prefill_value,) = ttft, prefill
            assert ttft_value > 0 and prefill_value > 0
            positions = [] if selected is None else selected.tolist()
            if strategy != "full":
                assert len(positions) == blend_log.selected_tokens and len(events) == blender.num_layers
            by_doc = Counter()
            for span in case["spans"]:
                by_doc[span["document_id"]] += sum(
                    span["start"] <= i < span["end"] for i in positions
                )
            prompt_size = len(case["prompt"])
            doc_sizes = [span["end"] - span["start"] for span in case["spans"]]
            if strategy == "full":
                positions = range(prompt_size)
                selected_total = prompt_size
                selected_docs = sum(doc_sizes)
                by_doc.update({
                    span["document_id"]: span["end"] - span["start"]
                    for span in case["spans"]
                })
                attention_queries = prompt_size * blender.num_layers
            else:
                selected_total = len(positions)
                selected_docs = sum(by_doc.values())
                check_layer = blender.common_metadata.check_layers[0]
                attention_queries = (
                    check_layer * (prompt_size - 1)
                    + selected_total * (blender.num_layers - check_layer)
                    + blender.num_layers
                )
                expected_doc = math.floor(sum(doc_sizes) * ratio / 100)
                assert selected_docs == expected_doc, (selected_docs, expected_doc)
            return {
                "case": case["id"], "group": case["group"], "strategy": strategy,
                "ratio": ratio, "prompt_tokens": prompt_size, "doc_sizes": doc_sizes,
                "gold": case["gold"], "text": output.text, "token_ids": output.token_ids,
                "logprobs": (
                    [{token: info.logprob for token, info in step.items()} for step in output.logprobs]
                    if output.logprobs else None
                ),
                "support_ids": case["support_ids"], "selected_by_doc": dict(by_doc),
                "evidence_tokens": sum(end - start for start, end in case["evidence_spans"]),
                "selected_evidence_tokens": sum(
                    sum(start <= i < end for i in positions)
                    for start, end in case["evidence_spans"]
                ),
                "selected_docs": selected_docs, "selected_prefix": selected_total,
                "total_attention_queries": attention_queries,
                "ttft_ms": ttft_value * 1000, "prefill_ms": prefill_value * 1000,
                "blend_ms": blend_log.blend_ms,
                "blend_compute_ms": sum(start.elapsed_time(end) for start, end in events),
                "request_ms": elapsed_ms, "documents": blend_log.docs.copy(),
                "em": exact_match(output.text, case["gold"]),
                "f1": f1_score(output.text, case["gold"]),
            }

        with (
            patch.object(processor, "process_outputs", observe_output),
            patch.object(blender, "process_qkv", observe_qkv),
            patch.object(blender.layerwise_model, "compute_layer", measure_compute),
            (args.output / "rows.jsonl").open("w", encoding="utf8") as stream,
        ):
            rng = random.Random(args.seed)
            for case in workloads:
                request(case, "blend", 0, 1)  # Populate/validate all original document KV first.
                if args.check_rope and case["group"] == "diagnostic":
                    rope_case = case
                    request(case, "blend", 15, 1)
                    rope_case = None
                    (args.output / "rope.json").write_text(
                        json.dumps(rope_results, indent=2), encoding="utf8"
                    )
                print(f"CASE {case['id']}: {len(case['prompt'])} tokens", flush=True)
                for repeat in range(args.repeats):
                    baseline = request(case, "full", None, args.max_new_tokens)
                    if checksum_cases:
                        strategies = [
                            (mode, ratio) for ratio in args.ratios
                            for mode in ("blend", "blend_no_checksum")
                        ]
                    else:
                        strategies = [("direct", 0), *[("blend", ratio) for ratio in args.ratios]]
                    rng.shuffle(strategies)
                    for strategy, ratio in [("full", None), *strategies]:
                        row = baseline if strategy == "full" else request(
                            case, strategy, ratio, args.max_new_tokens
                        )
                        assert all(doc["hit"] for doc in row["documents"])
                        row["repeat"] = repeat
                        row["first_match"] = row["token_ids"][:1] == baseline["token_ids"][:1]
                        row["full_match"] = row["token_ids"] == baseline["token_ids"]
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        print(f"  {row['strategy']} {row['ratio']} TTFT={row['ttft_ms']:.1f} "
                              f"EM={row['em']:.0f} exact={row['full_match']}", flush=True)
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--ssd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--seed", type=int, default=312)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--ratios", type=int, nargs="+", choices=RATIOS, default=RATIOS)
    parser.add_argument("--check-rope", action="store_true")
    parser.add_argument("--only-case", help="Run one of the generated workload IDs")
    parser.add_argument("--checksum-cases", nargs="+", help="Pair checksum on/off on these workloads")
    parser.add_argument("--logprobs", type=int, default=0, help="Save top-k logprobs per generated token")
    run(parser.parse_args())
