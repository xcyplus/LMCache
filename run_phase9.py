"""Phase 9 single-request warm-cache performance and correctness matrix."""

import argparse
from collections import defaultdict
import json
import logging
import os
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch


def main(args):
    args.output.mkdir(parents=True)
    os.environ.update(VLLM_USE_V1='1', VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_NO_USAGE_STATS='1',
                      VLLM_ATTENTION_BACKEND='FLASH_ATTN', LMCACHE_ENABLE_BLENDING='true',
                      LMCACHE_USE_LAYERWISE='true', LMCACHE_MAX_LOCAL_CPU_SIZE='0.1',
                      LMCACHE_FORCE_SKIP_SAVE='1', LMCACHE_TRACK_USAGE='false',
                      LMCACHE_DOCUMENT_KV_DIR=str((args.output / 'kv').resolve()),
                      LMCACHE_DOCUMENT_KV_MODEL_VERSION='mistral-7b-instruct-v0.2-local',
                      LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM='1', LMCACHE_DOCUMENT_KV_FLEX_ATTENTION='1',
                      LMCACHE_DOCUMENT_KV_LOAD_WORKERS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.compute.blend import LMCBlenderBuilder
    from lmcache.v1.compute.attention import flex_attn
    from phase3_sweep import BlendLog
    from eval_utils import exact_match, f1_score, normalize_answer
    from io_probe import residency
    from scheduled import ScheduledForward, eager_block_mask, VARIANTS

    assert not set(args.variants) - set(VARIANTS)
    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.accumulated_recompile_limit = 4096
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    model = LLM(model=args.model, dtype='bfloat16', max_model_len=16384, max_num_batched_tokens=16384,
                max_num_seqs=args.offer or 1, gpu_memory_utilization=.63, enforce_eager=True, enable_prefix_caching=False,
                disable_log_stats=False, worker_cls='lmcache.integration.vllm.document_kv_worker.DocumentKVWorker',
                kv_transfer_config=KVTransferConfig(kv_connector='LMCacheConnectorV1', kv_role='kv_both'))
    try:
        model.generate(['Warm up.'], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        model.llm_engine.stat_logger = None
        processor = model.llm_engine.output_processor
        store = get_kv_transfer_group()._lmcache_engine.document_kv_store
        blender = LMCBlenderBuilder.get(ENGINE_NAME)
        blender.common_metadata.check_layers[:] = [1]
        scheduled = ScheduledForward(blender)
        native = scheduled.model.vllm_model
        logits, ttft = [], []
        original_output = processor.process_outputs
        original_logits = native.compute_logits
        tokenizer = model.get_tokenizer()
        cases = json.loads(Path(args.cohort).read_text(encoding='utf8'))[:args.count]
        log = BlendLog()
        logging.getLogger('lmcache.v1.compute.blend.blender').addHandler(log)
        args.output.joinpath('config.json').write_text(json.dumps(dict(
            model=args.model, torch=torch.__version__, vllm=vllm.__version__, gpu=torch.cuda.get_device_name(),
            seed=312, count=len(cases), variants=args.variants, audit=args.audit, profile=args.profile,
            ratio=15, dtype=str(store.dtype), cache_checksum=store.verify_checksum, max_num_seqs=args.offer or 1,
            prefix_cache=False, max_output_tokens=128, document_lengths=[4096]*3,
            scoring_layers={str(k): [(2*i+1)*32//(2*k) for i in range(k)] for k in (8, 16, 32)},
        ), indent=2))

        def output(*pos, **kwargs):
            result = original_output(*pos, **kwargs)
            ttft.extend(kwargs['iteration_stats'].time_to_first_tokens_iter)
            return result

        def observe_logits(*pos, **kwargs):
            result = original_logits(*pos, **kwargs)
            if scheduled.audit and not logits and result is not None:
                logits.append(result[-1].float().detach().cpu())
            return result

        def offered_requests(case, stream):
            # Shared document/Prompt probes saturation and checks identical output across slots.
            # The vLLM scheduler determines how many requests are active at once.
            assert args.variants == ['pinned_cache'] and args.count == 1
            model_engine = model.llm_engine.engine_core.engine_core
            scheduler = model_engine.scheduler
            schedule = scheduler.schedule
            depth, slots = [], []

            def observe_schedule(*pos, **kwargs):
                result = schedule(*pos, **kwargs)
                depth.append(len(scheduler.running))
                return result

            def blend_one(tokens, documents, store, request_id, **kwargs):
                scheduled.configure('prophet')
                scheduled.profile, scheduled.audit = False, False
                scheduled.variant = 'pinned_cache'
                result = scheduled.blend(tokens, documents, store, request_id, **kwargs)
                slots.append(dict(request_id=request_id, slots=kwargs['slot_mapping'].tolist()))
                return result

            ttft.clear()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            prompts = [{'prompt_token_ids': case['prompt']} for _ in range(args.offer)]
            params = SamplingParams(temperature=0, max_tokens=128, seed=312, extra_args={
                'kv_transfer_params': {'lmcache_documents': case['spans']}})
            try:
                with patch.object(scheduler, 'schedule', observe_schedule), patch.object(blender, 'blend_documents', blend_one):
                    result = model.generate(prompts, params, use_tqdm=False)
            except Exception as error:
                stream.write(json.dumps(dict(status='failed', offered=args.offer, max_active=max(depth, default=0),
                                             request_ids=[r['request_id'] for r in slots], error=str(error)))+'\n')
                stream.flush()
                raise
            assert len(result) == len(slots) == len(ttft) == args.offer
            output_ids = [r.outputs[0].token_ids for r in result]
            stream.write(json.dumps(dict(status='ok', offered=args.offer, max_active=max(depth),
                                         output_equal=all(tokens == output_ids[0] for tokens in output_ids),
                                         output_tokens=output_ids[0], ttft_ms=[1000*x for x in ttft],
                                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                         e2e_ms=1000*(perf_counter()-started), requests=slots))+'\n')
            stream.flush()

        def request(case, variant, limit=128, audit=False, profile=False):
            log.reset()
            logits.clear()
            ttft.clear()
            scheduled.configure('prophet' if variant else None)
            scheduled.variant = variant or 'baseline'
            scheduled.audit, scheduled.profile = audit, profile
            blender.common_metadata.recomp_ratios[:] = [.15 if variant else 0.0]
            params = SamplingParams(temperature=0, max_tokens=limit, seed=312,
                                    extra_args={'kv_transfer_params': {'lmcache_documents': case['spans']}})
            torch.cuda.reset_peak_memory_stats()
            before = perf_counter()
            result = model.generate([{'prompt_token_ids': case['prompt']}], params, use_tqdm=False)[0]
            total_ms = (perf_counter() - before) * 1000
            assert result.prompt_token_ids == case['prompt'] and len(ttft) == 1
            if not variant:
                return None, None
            raw = result.outputs[0]
            docs = [i for s in case['spans'] for i in range(s['start'], s['end'])]
            evidence = {i for fact in case['evidence'] if fact['retained_count']
                        for i in range(fact['start'], fact['end'])}
            ranking = scheduled.ranking.tolist()
            selected = [docs[i] for i in ranking]
            expected_hits = 6 if variant in ('baseline', 'no_commit') else 3
            assert len(log.docs) == expected_hits and all(doc['hit'] for doc in log.docs)
            assert len(selected) == len(set(selected)) == int(len(docs)*.15)
            assert len(scheduled.work) == 64 and all(c == len(selected) for _, _, c in scheduled.work[-32:])
            covered = len(evidence.intersection(selected))
            count = int(variant[5:]) if variant.startswith(('score', 'early')) else 32
            scores = scheduled.scores / count
            assert scores.isfinite().all() and abs(scores.sum().item() - 1) < .001
            em, f1 = exact_match(raw.text, case['gold']), f1_score(raw.text, case['gold'])
            a, b = normalize_answer(raw.text), normalize_answer(case['gold'])
            if a != b and ({a, b} & {'yes','no','noanswer'}):
                f1 = 0
            breakdown = defaultdict(float)
            if profile:
                torch.cuda.synchronize()
                for phase, name, start, end in scheduled.detail:
                    breakdown[f'{phase}.{name}.gpu_ms'] += start.elapsed_time(end)
                for phase, name, duration in scheduled.snapshots:
                    breakdown[f'{phase}.{name}.cpu_ms'] += duration
                for phase, pairs in [('score', scheduled.events[:count if variant.startswith('early') else 32]),
                                     ('apply', scheduled.events[-32:])]:
                    breakdown[f'{phase}.compute_with_attention_and_scores.gpu_event_span_ms'] = sum(a.elapsed_time(b) for a,b in pairs)
            row = dict(question_id=case['id'], variant=variant, status='ok', ttft_ms=1000*ttft[0],
                       e2e_ms=total_ms, pass1_ms=scheduled.elapsed[0], pass2_ms=scheduled.elapsed[1],
                       predictions=raw.text, output_tokens=raw.token_ids, gold=case['gold'], em=em, f1=f1,
                       evidence_recall=covered / len(evidence) if evidence else None,
                       evidence_precision=covered / len(selected), covered=covered, evidence_count=len(evidence),
                       selected=selected, selected_scores=scores[scheduled.ranking].tolist(), scores=scores.tolist(),
                       document_positions=docs, doc_loads=expected_hits, profile=profile, h2d_bytes=scheduled.h2d_bytes if profile else None,
                       breakdown=dict(breakdown), retained_bytes=scheduled.retained_bytes,
                       pinned_bytes=scheduled.pinned_bytes, packed_h2d_bytes=scheduled.packed_h2d_bytes,
                       pinned_cache_fill_ms=scheduled.packed.warm_ms if variant == 'pinned_cache' else None,
                       temporary_peak_bytes=scheduled.temporary_peak_bytes, memory=scheduled.memory,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
            return row, (scheduled.audit_layers.copy(), logits[0]) if audit else None

        with (patch.object(processor, 'process_outputs', output), patch.object(native, 'compute_logits', observe_logits),
              patch.object(blender, 'blend_documents', scheduled.blend),
              patch.object(scheduled.model, 'compute_layer', scheduled.compute),
              patch.object(flex_attn, 'create_block_mask', eager_block_mask),
              args.output.joinpath('rows.jsonl').open('w', encoding='utf8') as stream):
            warmed = set()
            rng = random.Random(312)
            for index, case in enumerate(cases, 1):
                suffix = f"\nQuestion: {case['question']}\nAnswer only with the answer. [/INST]"
                encoding = tokenizer(suffix, add_special_tokens=False, return_offsets_mapping=True)
                start = case['spans'][-1]['end']
                assert list(encoding['input_ids']) == case['prompt'][start:]
                hi = len('\nQuestion: ') + len(case['question'])
                offsets = [i for i,(a,b) in enumerate(encoding['offset_mapping']) if a < hi and b > len('\nQuestion: ')]
                assert offsets and offsets == list(range(offsets[0], offsets[-1]+1))
                scheduled.query_start, scheduled.query_end = start + offsets[0], start + offsets[-1]+1
                try:
                    request(case, None, limit=1)
                    paths = sorted(store.directory.glob('*.pt'))
                    assert len(paths) == 3 and all(r['pages'] == r['resident'] for r in residency(paths, 'hot'))
                    if 'pinned_cache' in args.variants:
                        scheduled.packed.warm(case, store)
                    shape = len(case['prompt'])
                    if shape not in warmed:
                        request(case, 'baseline', limit=1)
                        if any(variant.startswith('packed') for variant in args.variants):
                            request(case, 'packed', limit=1)
                        if 'pinned_cache' in args.variants:
                            request(case, 'pinned_cache', limit=1)
                        warmed.add(shape)
                    if args.offer:
                        offered_requests(case, stream)
                        print(f'PROGRESS {index}/{len(cases)} offers={args.offer}', flush=True)
                        continue
                    variants = list(args.variants)
                    if not args.audit:
                        rng.shuffle(variants)
                    reference = None
                    for variant in variants:
                        row, values = request(case, variant, audit=args.audit, profile=args.profile)
                        if args.audit:
                            if variant == args.variants[0]:
                                reference = values
                            else:
                                assert reference is not None
                                old_layers, old_logits = reference
                                layers, logits_now = values
                                row['layer_sample_max_abs'] = {i: (layers[i].float()-old_layers[i].float()).abs().max().item() for i in layers}
                                row['logits_max_abs'] = (old_logits-logits_now).abs().max().item()
                        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                        stream.flush()
                    print(f'PROGRESS {index}/{len(cases)} {case["id"]}', flush=True)
                finally:
                    scheduled.packed.warmed = None
                    for path in store.directory.glob('*.pt'):
                        path.unlink()
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--count', type=int, default=35)
    parser.add_argument('--variants', nargs='+', required=True)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--offer', type=int, choices=(0, 1, 4, 8), default=0)
    main(parser.parse_args())
