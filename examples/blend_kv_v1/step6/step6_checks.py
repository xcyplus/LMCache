# SPDX-License-Identifier: Apache-2.0
"""Collect untimed kernel comparisons and cold-cache file I/O breakdowns."""

from collections import defaultdict
from time import perf_counter

import torch


def error(actual, reference):
    actual = actual.float()
    reference = reference.float()
    diff = actual - reference
    norm = reference.square().mean().sqrt().clamp_min(1e-12)
    return {
        "relative_rms": (diff.square().mean().sqrt() / norm).item(),
        "max_abs": diff.abs().max().item(),
        "finite": torch.isfinite(actual).all().item(),
    }


class AttentionCheck:
    def __init__(self):
        self.mode = None
        self.kv = {}
        self.records = defaultdict(dict)

    def compare_output(self, backend, original, *args):
        output = original(backend, *args)
        if self.mode != "compare":
            return output
        query, key, value, _, positions, metadata = args
        backend.use_flex_attention = False
        try:
            reference = original(
                backend, query, key, value, torch.empty_like(output), positions, metadata
            )
        finally:
            backend.use_flex_attention = True
        layer = self.records[len(self.records) - 1]
        layer["attention_output"] = error(output, reference)
        return output

    def capture_kv(self, index, result, positions):
        if self.mode is None:
            return
        _, key, value, *_ = result
        if self.mode == "record":
            self.kv[index] = (key.detach().cpu(), value.detach().cpu(), positions)
            return
        stored_key, stored_value, stored_positions = self.kv[index]
        if positions is not None:
            assert torch.equal(positions, stored_positions)
            selected = torch.zeros(key.size(0), dtype=torch.bool, device=key.device)
            selected[positions] = True
        else:
            selected = torch.ones(key.size(0), dtype=torch.bool, device=key.device)
        layer = self.records[index]
        for name, tensor, stored in [("key", key, stored_key), ("value", value, stored_value)]:
            reference = stored.to(tensor.device)
            layer[f"selected_{name}"] = error(tensor[selected], reference[selected])
            if positions is not None:
                layer[f"reused_{name}_equal"] = torch.equal(tensor[~selected], reference[~selected])


def timed_calls(call, result_list):
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return call(*args, **kwargs)
        finally:
            result_list.append((perf_counter() - start) * 1000)

    return wrapper
