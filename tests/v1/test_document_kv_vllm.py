# SPDX-License-Identifier: Apache-2.0
"""Opt-in DocCache CUDA tests using a local Llama-compatible checkpoint."""

from asyncio import CancelledError
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(
    not os.environ.get("LMCACHE_TEST_DOCUMENT_MODEL") or not torch.cuda.is_available(),
    reason="requires CUDA and LMCACHE_TEST_DOCUMENT_MODEL",
)
def test_document_prefill_then_ssd_hit(tmp_path):
    run_cuda_test("single", tmp_path)


@pytest.mark.skipif(
    not os.environ.get("LMCACHE_TEST_DOCUMENT_MODEL") or not torch.cuda.is_available(),
    reason="requires CUDA and LMCACHE_TEST_DOCUMENT_MODEL",
)
def test_multiple_documents(tmp_path):
    run_cuda_test("multiple", tmp_path)


def run_cuda_test(mode, tmp_path):
    # Each in-process vLLM engine owns process-global CUDA and ZMQ state.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode, str(tmp_path)],
        check=True,
        timeout=300,
    )


def run_document_cache_smoke(mode, tmp_path, monkeypatch):
    env = {
        "VLLM_USE_V1": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        "LMCACHE_ENABLE_BLENDING": "true",
        "LMCACHE_USE_LAYERWISE": "true",
        "LMCACHE_MAX_LOCAL_CPU_SIZE": "0.1",
        "LMCACHE_FORCE_SKIP_SAVE": "1",
        "LMCACHE_TRACK_USAGE": "false",
        "LMCACHE_DOCUMENT_KV_DIR": str(tmp_path),
        "LMCACHE_DOCUMENT_KV_MODEL_VERSION": "integration-test-model",
        # At 100% recompute the adapted prefix should match full prefill.
        "LMCACHE_BLEND_RECOMPUTE_RATIO": "1",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.document_kv import DocumentKVStore

    reads = []
    original_load = DocumentKVStore.load

    def load(store, key, num_tokens):
        layers = original_load(store, key, num_tokens)
        reads.append((key, layers is not None))
        return layers

    monkeypatch.setattr(DocumentKVStore, "load", load)
    llm = LLM(
        model=os.environ["LMCACHE_TEST_DOCUMENT_MODEL"],
        max_model_len=512,
        enforce_eager=True,
        enable_prefix_caching=False,
        worker_cls="lmcache.integration.vllm.document_kv_worker.DocumentKVWorker",
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheConnectorV1", kv_role="kv_both"
        ),
    )
    try:
        if mode == "single":
            check_single_document(llm, tmp_path, reads, SamplingParams)
        else:
            check_multiple_documents(llm, tmp_path, reads, SamplingParams, monkeypatch)
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


def check_single_document(llm, tmp_path, reads, SamplingParams):
    tokenizer = llm.get_tokenizer()
    document = tokenizer.encode(
        "The capital of France is Paris. It is located on the Seine.",
        add_special_tokens=False,
    )
    suffix = tokenizer.encode(
        "\nQuestion: What is the capital of France?\nAnswer:",
        add_special_tokens=False,
    )
    published = None
    for context in ("Document:\n", "Use the following reference document:\n"):
        prefix = tokenizer.encode(context, add_special_tokens=True)
        prompt = {"prompt_token_ids": prefix + document + suffix}
        request_params = {
            "kv_transfer_params": {
                "lmcache_document": {
                    "document_id": "France",
                    "start": len(prefix),
                    "end": len(prefix) + len(document),
                }
            }
        }
        baseline = llm.generate(
            [prompt], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False
        )
        started = perf_counter()
        output = llm.generate(
            [prompt],
            SamplingParams(temperature=0, max_tokens=1, extra_args=request_params),
            use_tqdm=False,
        )
        elapsed_ms = (perf_counter() - started) * 1000
        print(f"{context.strip()} DocCache e2e: {elapsed_ms:.1f} ms")
        assert output[0].outputs[0].token_ids == baseline[0].outputs[0].token_ids
        (path,) = tmp_path.glob("*.pt")
        current = (path, path.stat().st_mtime_ns, sha256(path.read_bytes()).digest())
        if published is None:
            published = current
        else:
            assert current == published
    assert reads == [(published[0].stem, False), (published[0].stem, True)]


def check_multiple_documents(llm, tmp_path, reads, SamplingParams, monkeypatch):
    from lmcache.v1.compute.blend.blender import LMCBlender

    llm.generate(
        ["Warm up the model."],
        SamplingParams(temperature=0, max_tokens=1),
        use_tqdm=False,
    )
    tokenizer = llm.get_tokenizer()
    prefix = tokenizer.encode("References:\n", add_special_tokens=True)
    separator = tokenizer.encode(
        "\nEnd of reference. Next reference:\n", add_special_tokens=False
    )
    suffix = tokenizer.encode(
        "\nQuestion: Which city and landmark does Atlas refer to? "
        "Answer only with the city and landmark.\nAnswer:",
        add_special_tokens=False,
    )
    a = ("A", "Atlas is covered by the Birch guide.")
    b = ("B", "The Birch guide lists the city of Kyoto and Kiyomizu-dera temple.")
    c = ("C", "The Cedar guide is about Paris and the Eiffel Tower.")
    d = ("D", "The Alder guide covers Lisbon and the Belém Tower.")
    updated_b = ("B", b[1] + " The temple is in eastern Kyoto.")
    all_new = [("E", a[1]), ("F", b[1]), ("G", c[1])]
    original_blend = LMCBlender.blend_documents
    last_blend = None
    observed_files = {}

    def track_blend(blender, *args, **kwargs):
        nonlocal last_blend
        last_blend = (blender, args, kwargs)
        return original_blend(blender, *args, **kwargs)

    monkeypatch.setattr(LMCBlender, "blend_documents", track_blend)

    def check_request(name, documents, expected_hits, ratio=1.0):
        nonlocal observed_files
        tokens, spans, per_document_tokens = list(prefix), [], []
        for document_id, text in documents:
            document_tokens = tokenizer.encode(text, add_special_tokens=False)
            start = len(tokens)
            tokens.extend(document_tokens)
            spans.append({"document_id": document_id, "start": start, "end": len(tokens)})
            per_document_tokens.append((document_id, document_tokens))
            tokens.extend(separator)
        tokens.extend(suffix)
        prompt = {"prompt_token_ids": tokens}
        options = {"temperature": 0, "max_tokens": 16}
        started = perf_counter()
        baseline = llm.generate([prompt], SamplingParams(**options), use_tqdm=False)
        baseline_ms = (perf_counter() - started) * 1000
        reads.clear()
        params = {"kv_transfer_params": {"lmcache_documents": list(reversed(spans))}}
        started = perf_counter()
        result = llm.generate(
            [prompt], SamplingParams(**options, extra_args=params), use_tqdm=False
        )
        duration_ms = (perf_counter() - started) * 1000
        expected = baseline[0].outputs[0]
        actual = result[0].outputs[0]
        first_match = actual.token_ids[0] == expected.token_ids[0]
        full_match = actual.token_ids == expected.token_ids
        print(
            f"DocCache case={name} ratio={ratio} baseline_ms={baseline_ms:.2f} "
            f"request_ms={duration_ms:.2f} first_match={first_match} "
            f"full_match={full_match} output={actual.text!r} "
            f"baseline={expected.text!r} hits={expected_hits}",
            flush=True,
        )
        if ratio == 1.0:
            assert first_match and full_match
        _, (_, parsed_spans, store, _), _ = last_blend
        assert [span.start for span in parsed_spans] == [span["start"] for span in spans]
        keys = list(dict.fromkeys(store.key(*entry) for entry in per_document_tokens))
        assert reads == list(zip(keys, expected_hits, strict=True))
        files = {
            path.stem: (path.stat().st_mtime_ns, sha256(path.read_bytes()).digest())
            for path in tmp_path.glob("*.pt")
        }
        assert all(files[key] == value for key, value in observed_files.items())
        assert set(files) - set(observed_files) == {
            key for key, hit in reads if not hit
        }
        observed_files = files
        return actual.token_ids

    check_request("ab_cold", [a, b], [False, False])
    check_request("ba_hit", [b, a], [True, True])
    check_request("abc_mixed", [a, b, c], [True, True, False])
    check_request("cab_hit", [c, a, b], [True, True, True])
    check_request("duplicate_hit_and_miss", [a, d, d, a], [True, False])
    check_request("ab_updated_partial", [a, updated_b], [True, False])
    check_request("abc_cold", all_new, [False, False, False])

    blender, args, kwargs = last_blend
    allocator = blender.gpu_connector.gpu_buffer_allocator
    used_bytes = allocator.allocator.total_allocated_size
    store = args[2]
    load_document = store.load
    second_key = reads[1][0]

    def fail_second_load(key, num_tokens):
        if key == second_key:
            raise OSError("injected SSD read failure")
        return load_document(key, num_tokens)

    with monkeypatch.context() as fault:
        fault.setattr(store, "load", fail_second_load)
        with pytest.raises(OSError, match="injected SSD read failure"):
            original_blend(blender, *args, **kwargs)
    assert allocator.allocator.total_allocated_size == used_bytes
    assert not blender.gpu_connector.buffer_mapping
    assert blender.document_reuse_mask is None
    print("DocCache buffer cleanup after SSD read failure: passed", flush=True)

    for error in (RuntimeError, CancelledError):
        def interrupt_after_load(*unused_args, **unused_kwargs):
            assert blender.gpu_connector.buffer_mapping
            assert allocator.allocator.total_allocated_size > used_bytes
            yield from ()
            raise error("injected interruption during blending")

        with monkeypatch.context() as fault:
            fault.setattr(blender.layerwise_model, "compute_layer", interrupt_after_load)
            with pytest.raises(error, match="injected interruption"):
                original_blend(blender, *args, **kwargs)
        assert allocator.allocator.total_allocated_size == used_bytes
        assert allocator.memcheck()
        assert not blender.gpu_connector.buffer_mapping
        assert blender.document_reuse_mask is None
        assert blender.metadata.imp_indices is None
        print(f"DocCache buffer cleanup after {error.__name__}: passed", flush=True)

    check_request("abc_recovered", [a, b, c], [True, True, True])
    blender.common_metadata.recomp_ratios[0] = 0.15
    sparse_a, sparse_b, sparse_c = [
        (f"sparse-{document_id}", text) for document_id, text in (a, b, c)
    ]
    check_request("sparse_ab_cold", [sparse_a, sparse_b], [False, False], ratio=0.15)
    mixed_tokens = check_request(
        "sparse_abc_mixed", [sparse_a, sparse_b, sparse_c], [True, True, False], ratio=0.15
    )
    hit_tokens = check_request(
        "sparse_abc_hit", [sparse_a, sparse_b, sparse_c], [True, True, True], ratio=0.15
    )
    cold_tokens = check_request(
        "sparse_abc_cold",
        [(f"cold-{document_id}", text) for document_id, text in (a, b, c)],
        [False, False, False],
        ratio=0.15,
    )
    assert mixed_tokens == hit_tokens == cold_tokens
    check_request(
        "sparse_cab_hit", [sparse_c, sparse_a, sparse_b], [True, True, True], ratio=0.15
    )


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        run_document_cache_smoke(sys.argv[1], Path(sys.argv[2]), patch)
