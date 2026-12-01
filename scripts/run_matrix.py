"""Serial Phase 10A controls using the frozen Phase 9 implementation."""

import argparse
from collections import defaultdict
import hashlib
from itertools import count
import json
import logging
import os
from pathlib import Path
import random
import resource
from time import perf_counter, time
import traceback
from unittest.mock import patch

MODES = {'M0': None, 'M3': 'baseline', 'M4': 'reuse', 'M4-ssd': 'reuse', 'M5': 'pinned_cache'}


def save(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    stream.flush()


def run(args):
    args.output.mkdir(parents=True)
    os.environ.update(VLLM_USE_V1='1', VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_NO_USAGE_STATS='1',
                      VLLM_ATTENTION_BACKEND='FLASH_ATTN', LMCACHE_ENABLE_BLENDING='true',
                      LMCACHE_USE_LAYERWISE='true', LMCACHE_MAX_LOCAL_CPU_SIZE='0.1', LMCACHE_CHUNK_SIZE='256',
                      LMCACHE_FORCE_SKIP_SAVE='1', LMCACHE_TRACK_USAGE='false',
                      LMCACHE_DOCUMENT_KV_DIR=str((args.output / 'kv').resolve()),
                      LMCACHE_DOCUMENT_KV_MODEL_VERSION='mistral-7b-instruct-v0.2-local',
                      LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM='1', LMCACHE_DOCUMENT_KV_FLEX_ATTENTION='1',
                      LMCACHE_DOCUMENT_KV_LOAD_WORKERS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.compute.blend import LMCBlenderBuilder
    from lmcache.v1.compute.attention import flex_attn
    from phase3_sweep import BlendLog
    from eval_utils import exact_match, f1_score, normalize_answer
    from io_probe import residency, snapshot
    from scheduled import ScheduledForward, eager_block_mask

    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.accumulated_recompile_limit = 4096
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    model = LLM(model=args.model, dtype='bfloat16', max_model_len=16384, max_num_batched_tokens=16384,
                max_num_seqs=1, gpu_memory_utilization=.63, enforce_eager=True, enable_prefix_caching=False,
                disable_log_stats=False, worker_cls='lmcache.integration.vllm.document_kv_worker.DocumentKVWorker',
                kv_transfer_config=KVTransferConfig(kv_connector='LMCacheConnectorV1', kv_role='kv_both'))
    try:
        model.generate(['Warm up.'], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        engine = model.llm_engine
        engine.stat_logger = None
        processor = engine.output_processor
        store = get_kv_transfer_group()._lmcache_engine.document_kv_store
        blender = LMCBlenderBuilder.get(ENGINE_NAME)
        blender.common_metadata.check_layers[:] = [1]
        scheduled = ScheduledForward(blender)
        tokenizer = model.get_tokenizer()
        assert not store.verify_checksum
        original_output, original_step = processor.process_outputs, engine.step
        emitted, stats_ttft, prefill, time_per_output = [], [], [], []
        sequence = count()
        log = BlendLog()
        logger = logging.getLogger('lmcache.v1.compute.blend.blender')
        logger.addHandler(log)
        args.output.joinpath('config.json').write_text(json.dumps({
            'experiment': args.experiment, 'variants': args.methods, 'cohort': str(args.cohort),
            'model': args.model, 'torch': torch.__version__, 'vllm': vllm.__version__,
            'gpu': torch.cuda.get_device_name(), 'precision': 'BF16', 'seed': 312, 'score_layers': 32,
            'ratio': .15, 'max_model_len': 16384, 'max_num_batched_tokens': 16384, 'max_num_seqs': 1,
            'gpu_memory_utilization': .63, 'max_output_tokens': 128, 'fixed_output': args.fixed_output,
            'client': 'in-process streaming output from engine.step()', 'prefix_caching': False,
            'read_checksum': store.verify_checksum, 'profile_only': args.profile,
        }, indent=2), encoding='utf8')

        def output(*pos, **kwargs):
            result = original_output(*pos, **kwargs)
            stats = kwargs['iteration_stats']
            stats_ttft.extend(stats.time_to_first_tokens_iter)
            prefill.extend(req.prefill_time for req in stats.finished_requests)
            return result

        def step(*pos, **kwargs):
            out = original_step(*pos, **kwargs)
            if any(item.outputs and item.outputs[0].token_ids for item in out):
                now = perf_counter()
                time_per_output.append(now)
                if not emitted:
                    emitted.append((now, time()))
            return out

        def paths_for(case):
            return [store.directory / (store.key(s['document_id'], case['prompt'][s['start']:s['end']]) + '.pt')
                    for s in case['spans']]

        def query_offsets(case):
            suffix = f"\nQuestion: {case['question']}\nAnswer only with the answer. [/INST]"
            enc = tokenizer(suffix, add_special_tokens=False, return_offsets_mapping=True)
            anchor = case['spans'][-1]['end']
            assert list(enc.input_ids) == case['prompt'][anchor:]
            lo = len('\nQuestion: ')
            hi = lo + len(case['question'])
            indices = [i for i, (a, b) in enumerate(enc.offset_mapping) if a < hi and b > lo]
            assert indices and indices == list(range(indices[0], indices[-1] + 1))
            scheduled.query_start = anchor + indices[0]
            scheduled.query_end = anchor + indices[-1] + 1

        def request(case, mode, limit=128, fixed=False, verify=False):
            emitted.clear()
            stats_ttft.clear()
            prefill.clear()
            time_per_output.clear()
            log.reset()
            variant = MODES.get(mode)
            scheduled.configure('prophet' if variant else None)
            scheduled.variant = variant or 'baseline'
            scheduled.profile = args.profile and variant is not None
            scheduled.audit = False
            blender.common_metadata.recomp_ratios[:] = [.15 if variant else 0.0]
            metadata = {'kv_transfer_params': {'lmcache_documents': case['spans']}} if mode != 'M0' else None
            if variant:
                query_offsets(case)
            paths = paths_for(case)
            is_storage = args.experiment == 'A4' and verify
            file_sizes = [path.stat().st_size for path in paths] if is_storage and mode != 'M0' else []
            pages = None
            if mode == 'M5':
                scheduled.packed.warm(case, store)
            if mode == 'M4-ssd' and verify:
                pages = residency(paths, 'cold')
                if any(p['resident'] for p in pages):
                    raise CacheStateError(f'Cold eviction left resident pages: {pages}')
            elif verify and mode not in ('M0', 'M5') and args.experiment != 'A7':
                pages = residency(paths, 'hot')
                assert all(p['resident'] == p['pages'] for p in pages)
            before_io = snapshot() if is_storage else None
            torch.cuda.reset_peak_memory_stats()
            start_epoch = time()
            started = perf_counter()
            request_id = 'phase10a-' + str(next(sequence))
            engine.add_request(request_id, {'prompt_token_ids': case['prompt']}, SamplingParams(
                temperature=0, max_tokens=limit, ignore_eos=fixed, seed=312, extra_args=metadata,
                output_kind=RequestOutputKind.CUMULATIVE))
            result = None
            while engine.has_unfinished_requests():
                for emission in engine.step():
                    if emission.request_id == request_id and emission.finished:
                        result = emission
            finished = perf_counter()
            finish_epoch = time()
            storage = snapshot() if is_storage else None
            assert result is not None and result.prompt_token_ids == case['prompt'] and len(emitted) == len(stats_ttft) == 1
            result_tokens = result.outputs[0].token_ids
            if fixed:
                assert len(result_tokens) == limit
            docs = [i for span in case['spans'] for i in range(span['start'], span['end'])]
            sizes = [span['end'] - span['start'] for span in case['spans']]
            prediction = result.outputs[0].text
            selected = [docs[i] for i in scheduled.ranking.tolist()] if variant else []
            if variant:
                assert len(selected) == int(.15*len(docs)) and len(scheduled.work) == 64
            ranked_scores = (scheduled.scores[scheduled.ranking] / 32).tolist() if variant else []
            evidence = {i for fact in case.get('evidence', []) if fact['retained_count']
                        for i in range(fact['start'], fact['end'])}
            covered = len(evidence.intersection(selected))
            hits = log.docs[:len(sizes)] if variant else []
            hit_tokens = sum(size for size, info in zip(sizes, hits, strict=bool(variant)) if info['hit'])
            if args.experiment in ('A1', 'A4', 'Q1') and variant:
                assert hit_tokens == len(docs)
            proc_bytes = storage[1] - before_io[1] if storage else None
            nvme_bytes = sum(storage[0][name][1] - before_io[0][name][1] for name in ('nvme1n1','nvme2n1')) if storage else None
            md_bytes = storage[0]['md0'][1] - before_io[0]['md0'][1] if storage else None
            verified = None
            if is_storage and mode == 'M4-ssd':
                verified = min(proc_bytes, nvme_bytes, md_bytes) >= sum(file_sizes)*.95
            elif is_storage and mode in ('M3', 'M4'):
                verified = proc_bytes < .01*sum(file_sizes) and md_bytes < .05*sum(file_sizes)
            elif is_storage and mode == 'M5':
                verified = scheduled.pinned_bytes > 0 and proc_bytes < .01*sum(file_sizes)
            breakdown = defaultdict(float)
            if scheduled.profile:
                for phase, name, a, b in scheduled.detail:
                    breakdown[f'{phase}.{name}.gpu_ms'] += a.elapsed_time(b)
                for phase, name, value in scheduled.snapshots:
                    breakdown[f'{phase}.{name}.cpu_ms'] += value
            f1 = f1_score(prediction, case['gold'])
            a, b = normalize_answer(prediction), normalize_answer(case['gold'])
            if a != b and ({a, b} & {'yes', 'no', 'noanswer'}):
                f1 = 0
            state = 'ssd' if mode == 'M4-ssd' else 'pinned' if mode == 'M5' else 'page' if variant else 'none'
            row = dict(experiment_id=args.experiment, method=mode, variant=variant, sample_id=case['id'],
                       question_id=case['id'], trace_id=case.get('trace_id', case['id']), scenario=case.get('scenario'),
                       run_id=args.output.name, request_id=request_id, status='invalid_cache_state' if verified is False else 'ok', seed=312,
                       commit_id='a5c814cb47e8cbe93d85968919790a2629456bc9', cache_condition=state, cache_state=state,
                       target_hit_ratio=1 if variant else 0,
                       document_ids=[s['document_id'] for s in case['spans']], versions=['frozen']*len(sizes),
                       prompt_hash=hashlib.sha256(json.dumps(case['prompt']).encode()).hexdigest(),
                       doc_tokens=len(docs), document_tokens_each=sizes[0] if len(set(sizes)) == 1 else None,
                       nondoc_tokens=len(case['prompt'])-len(docs), output_tokens=len(result_tokens), token_ids=result_tokens,
                       doc_hit_tokens=hit_tokens, prefix_hit_tokens=0, miss_tokens=len(docs)-hit_tokens if variant else 0,
                       pinned_hit_tokens=hit_tokens if mode == 'M5' else 0,
                       page_hit_tokens=hit_tokens if state == 'page' and pages else None,
                       physical_ssd_tokens=hit_tokens if state == 'ssd' and verified else 0 if state != 'ssd' else None,
                       target_recompute_ratio=.15 if variant else None, selected_recompute_tokens=len(selected),
                       actual_recompute_tokens=len(selected) if variant else len(docs),
                       token_layer_work=sum(item[2] for item in scheduled.work) if variant else 32*len(docs),
                       configured_concurrency=1, active_requests=1, arrival_ts=start_epoch, first_token_ts=emitted[0][1],
                       finish_ts=finish_epoch, ttft_ms=1000*(emitted[0][0]-started),
                       engine_ttft_ms=1000*stats_ttft[0], prefill_ms=1000*prefill[0] if prefill else None,
                       e2e_ms=1000*(finished-started), tpot_ms=1000*(time_per_output[-1]-emitted[0][0])/(len(result_tokens)-1) if len(result_tokens)>1 else None,
                       pass1_ms=scheduled.elapsed[0] if variant else None, pass2_ms=scheduled.elapsed[1] if variant else None,
                       pinned_fill_ms=scheduled.packed.warm_ms if mode == 'M5' else None, pinned_bytes=scheduled.pinned_bytes,
                       ssd_read_bytes=nvme_bytes, process_read_bytes=proc_bytes, md_read_bytes=md_bytes,
                       cache_verified=verified, io_evidence_valid=verified, page_stats=pages, logical_files_bytes=sum(file_sizes),
                       breakdown=dict(breakdown), profile=args.profile, h2d_bytes=scheduled.h2d_bytes if args.profile else None,
                       peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                       peak_host_rss_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       prediction=prediction, gold=case['gold'] if case.get('has_gold', True) else None,
                       ground_truth=case['gold'] if case.get('has_gold', True) else None,
                       em=exact_match(prediction, case['gold']) if case.get('has_gold', True) else None,
                       f1=f1 if case.get('has_gold', True) else None,
                       selected=selected, selected_scores=ranked_scores, evidence_count=len(evidence), covered=covered,
                       evidence_coverage=covered/len(evidence) if evidence and variant else None,
                       evidence_precision=covered/len(selected) if selected else None,
                       error_reason='page/device evidence did not match target' if verified is False else None,
                       document_io=log.docs.copy())
            scheduled.packed.warmed = None
            return row

        cases = json.loads(args.cohort.read_text(encoding='utf8'))
        rng = random.Random(312)
        warm_cases = json.loads(args.warm_cohort.read_text(encoding='utf8')) if args.warm_cohort else []
        warmed_shapes = set()
        with (patch.object(processor, 'process_outputs', output), patch.object(engine, 'step', step),
              patch.object(blender, 'blend_documents', scheduled.blend),
              patch.object(scheduled.model, 'compute_layer', scheduled.compute),
              patch.object(flex_attn, 'create_block_mask', eager_block_mask),
              args.output.joinpath('rows.jsonl').open('w', encoding='utf8') as out,
              args.output.joinpath('smoke.jsonl').open('w', encoding='utf8') as smoke):
            for case in warm_cases:
                request(case, 'prime', 1)
            # QA warms the first three cases without scoring them, then runs the full frozen cohort.
            warmup = cases[:args.skip] if args.skip else ([] if args.experiment == 'A7' else cases[:3])
            for case in warmup:
                if not all(path.exists() for path in paths_for(case)):
                    request(case, 'prime', 1)
                for method in args.methods:
                    save(smoke, request(case, method, 2))
            official = cases[args.skip:]
            for idx, case in enumerate(official, 1):
                if args.deadline and time() >= args.deadline:
                    print(f'DEADLINE {idx-1}/{len(official)}', flush=True)
                    break
                active_method = None
                try:
                    if args.experiment != 'A7' and not all(path.exists() for path in paths_for(case)):
                        request(case, 'prime', 1)
                    shape = len(case['prompt'])
                    if shape not in warmed_shapes and args.experiment != 'A7':
                        for method in args.methods:
                            request(case, method, 1)
                        warmed_shapes.add(shape)
                    methods = list(args.methods)
                    rng.shuffle(methods)
                    quality = {}
                    for method in methods:
                        active_method = method
                        try:
                            row = request(case, method, limit=128, fixed=args.fixed_output, verify=True)
                        except CacheStateError as e:
                            row = dict(experiment_id=args.experiment, method=method, sample_id=case['id'],
                                       cache_condition='ssd', status='blocked', error_reason=str(e))
                        save(out, row)
                        if row.get('token_ids') is not None and method != 'M0':
                            quality[method] = (row['token_ids'], row['selected'], row['selected_scores'])
                    if args.experiment == 'A4' and len(quality) > 1:
                        ref = next(iter(quality.values()))
                        assert all(x == ref for x in quality.values()), (case['id'], 'storage parity')
                    print(f'PROGRESS {idx}/{len(official)} {case["id"]}', flush=True)
                except Exception as e:
                    save(out, dict(experiment_id=args.experiment, method=active_method, sample_id=case['id'],
                                   status='failed', error_reason=str(e)))
                    traceback.print_exc()
                    raise
                finally:
                    if args.experiment == 'Q1':
                        for path in paths_for(case):
                            path.unlink(missing_ok=True)
            if args.experiment != 'Q1':
                for path in store.directory.glob('*.pt'):
                    path.unlink()
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


class CacheStateError(RuntimeError):
    """The intended OS cache state could not be established."""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', required=True, choices=['Q1', 'A1', 'A4', 'A7'])
    parser.add_argument('--model', required=True)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--warm-cohort', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', required=True, choices=MODES)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--fixed-output', action='store_true')
    parser.add_argument('--deadline', type=int)
    parser.add_argument('--profile', action='store_true')
    run(parser.parse_args())
