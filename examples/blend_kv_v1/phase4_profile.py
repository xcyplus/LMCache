# SPDX-License-Identifier: Apache-2.0
"""Profile baseline DocCache I/O and GPU stages in a dedicated Linux cache."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from unittest.mock import patch

import torch

from phase3_sweep import run


def physical_bytes():
    return next(
        int(line.split()[1])
        for line in Path("/proc/self/io").read_text().splitlines()
        if line.startswith("read_bytes:")
    )


def evict_page_cache(path):
    with path.open("rb") as file:
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def profile(args):
    from contextlib import ExitStack

    active = None
    inside_qkv = False
    generation = 0
    # These modules require the same V1 setup as the measured runner.
    os.environ.update(VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    import lmcache.c_ops as ops
    from lmcache.v1.compute.attention.flash_attn import LMCFlashAttnBackend
    from lmcache.v1.compute.blend.blender import LMCBlender
    from lmcache.v1.document_kv import DocumentKVStore

    def gpu_bucket(label, method):
        def measured(*pos, **kw):
            if active is None:
                return method(*pos, **kw)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = method(*pos, **kw)
            end.record()
            active["events"][label].append((begin, end))
            return result
        return measured

    def wall_bucket(label, method):
        def measured(*pos, **kw):
            if active is None:
                return method(*pos, **kw)
            begin = perf_counter()
            try:
                return method(*pos, **kw)
            finally:
                active["wall"][label] += (perf_counter() - begin) * 1000
        return measured

    original_blend = LMCBlender.blend_documents
    original_sync = torch.cuda.synchronize
    original_qkv = LMCBlender.process_qkv
    original_copy = torch.Tensor.copy_
    original_setitem = torch.Tensor.__setitem__
    original_contiguous = torch.Tensor.contiguous
    original_cpu = torch.Tensor.cpu
    reports = []

    def blend(self, tokens, docs, store, request_id, **kwargs):
        nonlocal active, generation
        generation += 1
        cold = generation > 1 and args.drop_pages
        if cold:
            for path in args.ssd.glob("*.pt"):
                evict_page_cache(path)
        active = {"events": defaultdict(list), "wall": defaultdict(float)}
        before = physical_bytes()
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        start = perf_counter()
        try:
            original_blend(self, tokens, docs, store, request_id, **kwargs)
            total = (perf_counter() - start) * 1000
            physical = physical_bytes() - before
            major_faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
            original_sync()
            report = dict(
                request_id=request_id, ratio=self.common_metadata.recomp_ratios[0],
                layer=self.common_metadata.check_layers[0], generation=generation,
                documents=len(docs), tokens=len(tokens), cold_eviction_requested=cold,
                blend_request_ms=total, physical_read_bytes=physical, major_faults=major_faults,
                wall_ms=dict(active["wall"]), gpu_ms={
                    label: sum(a.elapsed_time(b) for a, b in pairs)
                    for label, pairs in active["events"].items()
                },
            )
            reports.append(report)
            print("PROFILE " + json.dumps(report), flush=True)
        finally:
            active = None

    def qkv(*pos, **kw):
        nonlocal inside_qkv
        inside_qkv = True
        try:
            return original_qkv(*pos, **kw)
        finally:
            inside_qkv = False

    def copy(dest, src, *pos, **kw):
        if active is not None:
            if src.device.type == "cpu" and dest.is_cuda:
                return gpu_bucket("explicit_h2d", original_copy)(dest, src, *pos, **kw)
            if dest.is_cuda and inside_qkv:
                return gpu_bucket("merge_in_blend", original_copy)(dest, src, *pos, **kw)
            if dest.device.type == src.device.type == "cpu":
                return wall_bucket("explicit_cpu_copy", original_copy)(dest, src, *pos, **kw)
        return original_copy(dest, src, *pos, **kw)

    def setitem(dest, key, value):
        if active is not None and dest.is_cuda and inside_qkv:
            return gpu_bucket("merge_in_blend", original_setitem)(dest, key, value)
        return original_setitem(dest, key, value)

    def contiguous(tensor, *pos, **kw):
        if active is not None and tensor.device.type == "cpu" and not tensor.is_contiguous():
            return wall_bucket("explicit_cpu_materialize", original_contiguous)(tensor, *pos, **kw)
        return original_contiguous(tensor, *pos, **kw)

    def to_cpu(tensor, *pos, **kw):
        if active is not None and tensor.is_cuda:
            return wall_bucket("gpu_to_cpu", original_cpu)(tensor, *pos, **kw)
        return original_cpu(tensor, *pos, **kw)

    with ExitStack() as stack:
        targets = (
            (LMCBlender, "blend_documents", blend),
            (LMCBlender, "process_qkv", qkv),
            (DocumentKVStore, "_checksum", wall_bucket("checksum_and_faults", DocumentKVStore._checksum)),
            (torch, "load", wall_bucket("torch_load_map_plus_metadata", torch.load)),
            (torch.serialization, "_load", wall_bucket("deserialize_metadata", torch.serialization._load)),
            (torch.UntypedStorage, "from_file", wall_bucket("mmap_setup", torch.UntypedStorage.from_file)),
            (torch.Tensor, "copy_", copy),
            (torch.Tensor, "__setitem__", setitem),
            (torch.Tensor, "contiguous", contiguous),
            (torch.Tensor, "cpu", to_cpu),
            (torch.cuda, "synchronize", wall_bucket("cuda_sync_wait", original_sync)),
            (torch, "topk", gpu_bucket("selection_topk", torch.topk)),
            (torch, "sort", gpu_bucket("selection_sort", torch.sort)),
            (LMCFlashAttnBackend, "forward_selected", gpu_bucket(
                "selected_attention", LMCFlashAttnBackend.forward_selected
            )),
            (LMCFlashAttnBackend, "forward_contiguous", gpu_bucket(
                "dense_attention", LMCFlashAttnBackend.forward_contiguous
            )),
            (ops, "single_layer_kv_transfer", gpu_bucket("paged_kv_merge", ops.single_layer_kv_transfer)),
            (torch, "stack", wall_bucket("tensor_stack_cpu_dispatch", torch.stack)),
        )
        for obj, name, replacement in targets:
            stack.enter_context(patch.object(obj, name, replacement))
        run(args)

    disk_probe = []
    for path in sorted(args.ssd.glob("*.pt")):
        path_size = path.stat().st_size
        for cold in (True, False):
            if cold:
                evict_page_cache(path)
            with path.open("rb") as stream:
                before = physical_bytes()
                start = perf_counter()
                loaded = 0
                while block := stream.read(4 * 1024 * 1024):
                    loaded += len(block)
                elapsed = (perf_counter() - start) * 1000
                assert loaded == path_size
                disk_probe.append(dict(
                    file=path.name, bytes=loaded, eviction_requested=cold,
                    physical_bytes=physical_bytes() - before, elapsed_ms=elapsed,
                ))
    (args.output / "profile.json").write_text(
        json.dumps({"requests": reports, "pread_equivalent": disk_probe}, indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "ssd", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--drop-pages", action="store_true")
    args = parser.parse_args()
    args.model_version = "phase4-isolated"
    args.only_case = "5a828c8355429966c78a6a50:multi"
    args.cases, args.seed, args.repeats = 6, 312, 1
    args.ratios, args.max_new_tokens, args.logprobs = (15, 75, 100), 1, 0
    args.check_rope = False
    profile(args)
