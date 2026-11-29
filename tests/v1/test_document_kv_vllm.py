# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-document CUDA test using a local Llama checkpoint."""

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
    # The in-process vLLM engine owns process-global CUDA and ZMQ state.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        check=True,
        timeout=300,
    )


def run_document_cache_smoke(tmp_path, monkeypatch):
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
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        run_document_cache_smoke(Path(sys.argv[1]), patch)
