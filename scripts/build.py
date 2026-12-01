"""Model and storage glue for independent document KV."""

import io
from functools import partial
from hashlib import sha256
from pickle import UnpicklingError
from time import perf_counter

import torch

from exact_suffix import prefill
from probe import timed


READ_ERRORS = (OSError, RuntimeError, ValueError, EOFError, TypeError, UnpicklingError)


def read_kv(paths, digests):
    layers = None
    nbytes = 0
    for path, digest in zip(paths, digests, strict=True):
        raw = path.read_bytes()
        nbytes += len(raw)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f'Invalid payload checksum in {path.name}')
        chunk = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        if not isinstance(chunk, list) or not chunk or any(
                not isinstance(x, torch.Tensor) or x.ndim != 3 or x.shape[0] != 2 for x in chunk):
            raise ValueError('Invalid extent KV layout')
        if layers is None:
            layers = [[] for _ in chunk]
        for pieces, kv in zip(layers, chunk, strict=True):
            pieces.append(kv)
    return ([torch.cat(pieces, dim=1) for pieces in layers] if layers else None), nbytes


def encode_extents(kv, chunk_size):
    encoded = []
    for start in range(0, kv[0].shape[1], chunk_size):
        output = io.BytesIO()
        torch.save([layer[:, start:start+chunk_size].clone() for layer in kv], output)
        encoded.append(output.getvalue())
    return encoded


def build_version(store, target, doc, version, *, allow_prefix=True, first_layer_done=None):
    start = perf_counter()
    plan = store.begin(doc, version, allow_prefix=allow_prefix)
    if plan is None:
        return dict(status='skipped', cache_state=store.state(doc, version))
    try:
        read_start = perf_counter()
        try:
            paths = store.prefix_files(plan)
            prefix, read_bytes = read_kv(paths, store.digests(paths))
            if prefix is not None:
                native = target.vllm_model
                width = native.model.layers[0].self_attn.kv_size
                dtype = next(native.parameters()).dtype
                if len(prefix) != target.num_layers or any(
                        tuple(x.shape)!=(2,plan.prefix_tokens,width) or x.dtype!=dtype for x in prefix):
                    raise ValueError('Invalid assembled prefix KV layout')
        except (KeyError, *READ_ERRORS):
            if not plan.extents:
                raise
            store.fail(plan)
            fallback = build_version(store, target, doc, version, allow_prefix=False, first_layer_done=first_layer_done)
            fallback.update(prefix_fallback=True, build_ms=(perf_counter()-start)*1000)
            return fallback
        read_ms = (perf_counter()-read_start)*1000 if plan.extents else None
        suffix = plan.tokens[plan.prefix_tokens:]
        gpu_ms = forward_ms = encode_ms = None
        payloads = []
        if suffix:
            forward = partial(prefill, first_layer_done=first_layer_done)
            (kv, _), forward_ms, gpu_ms = timed(torch, forward, target, suffix, prefix)
            encode_start = perf_counter()
            payloads = encode_extents(kv, store.chunk)
            encode_ms = (perf_counter()-encode_start)*1000
        write_start = perf_counter()
        store.commit(plan, payloads)
        return dict(status='ok', cache_state='READY', doc_id=doc, version_id=version,
                    token_count=len(plan.tokens), prefix_tokens=plan.prefix_tokens,
                    recompute_tokens=len(suffix), ssd_read_bytes=read_bytes,
                    ssd_write_bytes=sum(map(len,payloads)), physical_cache_bytes=store.physical_bytes(),
                    logical_cache_bytes=store.logical_bytes(), disk_read_ms=read_ms,
                    commit_ms=(perf_counter()-write_start)*1000, forward_ms=forward_ms,
                    encode_ms=encode_ms, gpu_ms=gpu_ms, build_ms=(perf_counter()-start)*1000)
    except BaseException:
        store.fail(plan)
        raise
