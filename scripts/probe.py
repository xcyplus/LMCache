"""Verify exact suffix injection against the independent full prefill path."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from exact_suffix import prefill


def timed(torch, fn, *args):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    wall = perf_counter()
    start.record()
    result = fn(*args)
    end.record()
    end.synchronize()
    return result, 1000*(perf_counter()-wall), start.elapsed_time(end)


def error(actual, reference):
    a, b = actual.float(), reference.float()
    delta = a-b
    return {'max_abs': delta.abs().max().item(),
            'relative_rms': (delta.norm()/b.norm().clamp_min(1e-12)).item()}


def compare(torch, actual, expected):
    assert len(actual) == len(expected) == 32
    out = []
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        assert left.shape == right.shape and left.dtype == right.dtype
        out.append(dict(layer=index, k=error(left[0], right[0]), v=error(left[1], right[1])))
    return out


def longest_prefix(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return min(len(a), len(b))


def main(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.compute.blend import LMCBlenderBuilder

    args.output.mkdir(parents=True)
    client = LLM(model=args.model, dtype='bfloat16', max_model_len=16384, max_num_batched_tokens=16384,
                 max_num_seqs=1, gpu_memory_utilization=.55, enforce_eager=True, enable_prefix_caching=False,
                 worker_cls='lmcache.integration.vllm.document_kv_worker.DocumentKVWorker',
                 kv_transfer_config=KVTransferConfig(kv_connector='LMCacheConnectorV1', kv_role='kv_both'))
    try:
        client.generate(['Warm up.'], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        blender = LMCBlenderBuilder.get(ENGINE_NAME)
        target = blender.layerwise_model
        config = dict(model=args.model, gpu=torch.cuda.get_device_name(), pytorch=torch.__version__,
                      vllm=vllm.__version__, dtype='BF16', chunk_tokens=256, size=args.length, repeat=args.repeats)
        args.output.joinpath('config.json').write_text(json.dumps(config, indent=2))
        case = json.loads(args.cohort.read_text(encoding='utf8'))[0]
        doc = case['spans'][0]
        ids = case['prompt'][doc['start']:doc['start']+args.length]
        assert len(ids) == args.length
        alt = lambda x: (x+1) % len(client.get_tokenizer())
        midpoint = args.length//2
        variants = [
            ('head', [alt(ids[0]), *ids[1:]]),
            ('middle', [*ids[:midpoint], alt(ids[midpoint]), *ids[midpoint+1:]]),
            ('tail', [*ids[:-4], alt(ids[-4]), *ids[-3:]]),
        ]
        if args.length < 4096:
            variants.extend([('insert', ids[:midpoint]+[alt(ids[midpoint])]+ids[midpoint:]),
                             ('delete', ids[:midpoint]+ids[midpoint+1:]), ('truncate', ids[:midpoint]),
                             ('identical', ids), ('append', ids+[alt(ids[-1]), ids[-1]])])
        legacy = []
        with torch.inference_mode():
            for _ in target.compute_layer(torch.tensor(ids), capture_kv=lambda k,v: legacy.append(torch.stack((k,v)).cpu())):
                pass
        old, _ = prefill(target, ids)
        legacy_errors = compare(torch, old, legacy)
        assert max(item[k]['relative_rms'] for item in legacy_errors for k in ('k','v')) < .02
        args.output.joinpath('static_compare.json').write_text(json.dumps(legacy_errors))
        with args.output.joinpath('rows.jsonl').open('w') as stream:
            def one(name, source_ids, source_kv, changed, trial):
                p = longest_prefix(source_ids, changed)//256*256
                if source_ids == changed:
                    p = len(changed)
                prefix = [layer[:,:p,:].contiguous() for layer in source_kv] if p else None
                (full, full_logits), full_ms, full_gpu = timed(torch, prefill, target, changed)
                if p == len(changed):
                    result, logits, incr_ms, incr_gpu = prefix, None, None, None
                else:
                    (new, logits), incr_ms, incr_gpu = timed(torch, prefill, target, changed[p:], prefix)
                    result = [torch.cat((a,b),dim=1) for a,b in zip(prefix,new)] if prefix else new
                errs = compare(torch, result, full)
                logit_err = error(logits,full_logits) if logits is not None else None
                metrics = dict(case_id=name, repeat=trial, token_count=len(changed), prefix_tokens=p,
                               recompute_tokens=len(changed)-p, full_ms=full_ms, full_gpu_event_ms=full_gpu,
                               suffix_ms=incr_ms, suffix_gpu_event_ms=incr_gpu,
                               prefix_tensor_bytes=sum(x.nbytes for x in prefix) if prefix else 0,
                               kv_max_abs=max(t[k]['max_abs'] for t in errs for k in ('k','v')),
                               kv_max_relative_rms=max(t[k]['relative_rms'] for t in errs for k in ('k','v')),
                               logits=logit_err, first_token_equal=int(logits.argmax())==int(full_logits.argmax()) if logits is not None else None,
                               per_layer=errs, status='ok')
                if metrics['kv_max_relative_rms'] > .02 or logit_err and logit_err['relative_rms'] > .02:
                    metrics['status']='failed_tolerance'
                stream.write(json.dumps(metrics)+'\n'); stream.flush()
                print(name, trial, p, round(full_ms,2), incr_ms, metrics['kv_max_relative_rms'], metrics['status'], flush=True)
                assert metrics['status']=='ok', (name,trial)
                return result

            for trial in range(args.repeats):
                for name, changed in variants:
                    one(name, ids, old, changed, trial)
            if args.length < 4096:
                v2 = variants[1][1]
                v2kv = one('chain_v2', ids, old, v2, 0)
                v3 = [*v2[:-1], alt(v2[-1]), v2[-1]]
                one('chain_v3', v2, v2kv, v3, 0)
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
