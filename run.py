"""Run Phase 7 against the locked DocCache runtime."""

import argparse
import json
import logging
import os
from pathlib import Path
import random
from time import perf_counter
import traceback
from unittest.mock import patch

from workload import validate_mapping, workloads

RATIOS = (0, 15, 20, 50, 100)


def positions(values):
    return [index for lo, hi in values for index in range(lo, hi)]


def log_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    stream.flush()


def run(args):
    os.environ.update(
        VLLM_USE_V1='1', VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_NO_USAGE_STATS='1',
        VLLM_ATTENTION_BACKEND='FLASH_ATTN', LMCACHE_ENABLE_BLENDING='true',
        LMCACHE_USE_LAYERWISE='true', LMCACHE_MAX_LOCAL_CPU_SIZE='0.1',
        LMCACHE_FORCE_SKIP_SAVE='1', LMCACHE_TRACK_USAGE='false',
        LMCACHE_DOCUMENT_KV_DIR=str(args.output / 'kv'),
        LMCACHE_DOCUMENT_KV_MODEL_VERSION='mistral-7b-instruct-v0.2-local',
        LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM='1', LMCACHE_DOCUMENT_KV_FLEX_ATTENTION='1',
        LMCACHE_DOCUMENT_KV_LOAD_WORKERS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
    )
    import torch
    import vllm
    import transformers
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    from lmcache.v1.compute.blend import LMCBlenderBuilder
    from lmcache.v1.compute.attention import flex_attn
    from phase3_sweep import BlendLog
    from eval_utils import exact_match, f1_score, normalize_answer

    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.accumulated_recompile_limit = 4096
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    args.output.mkdir(parents=True)
    validate_mapping()
    llm = LLM(
        model=args.model, dtype='bfloat16', max_model_len=16384, max_num_batched_tokens=16384,
        max_num_seqs=1, gpu_memory_utilization=0.63, enforce_eager=True,
        enable_prefix_caching=False, disable_log_stats=False,
        worker_cls='lmcache.integration.vllm.document_kv_worker.DocumentKVWorker',
        kv_transfer_config=KVTransferConfig(kv_connector='LMCacheConnectorV1', kv_role='kv_both'),
    )
    try:
        llm.generate(['Warm up.'], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        processor = llm.llm_engine.output_processor
        llm.llm_engine.stat_logger = None
        store = get_kv_transfer_group()._lmcache_engine.document_kv_store
        blender = LMCBlenderBuilder.get(ENGINE_NAME)
        blender.common_metadata.check_layers[:] = [1]
        assert not store.verify_checksum
        assert all(layer.use_flex_attention for layer in blender.layerwise_model.lmc_attn_layers)
        args.output.joinpath('config.json').write_text(json.dumps(dict(
            mode=args.mode, seed=args.seed, model=args.model, tokenizer=type(llm.get_tokenizer()).__name__,
            data=str(args.data), count=args.count, torch=torch.__version__, vllm=vllm.__version__,
            transformers=transformers.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
            dtype=str(store.dtype), selection_layer=1, block_mask_size=flex_attn._BLOCK_MASK_SIZE,
            kernel_tile=[32, 32], prefix_cache=False, checksum=store.verify_checksum,
            max_output_tokens=128, temperature=0, ratios=RATIOS,
        ), indent=2))
        cases = json.loads(args.data.read_text(encoding='utf8'))[:args.count]
        tokenizer = llm.get_tokenizer()
        for case in cases:
            for fact in case['evidence']:
                if fact['retained_count']:
                    ids = tokenizer.encode(' ' + fact['sentence'], add_special_tokens=False)
                    assert case['prompt'][fact['start']:fact['end']] == ids[:fact['retained_count']]
                    sentences = dict(case['context'])[fact['title']]
                    assert sentences[fact['sentence_index']] == fact['sentence']
                    begin = sum(len(text) + 1 for text in sentences[:fact['sentence_index']])
                    fact.update(source_char_start=begin, source_char_end=begin + len(fact['sentence']))
        args.output.joinpath('workloads.json').write_text(json.dumps(cases, ensure_ascii=False), encoding='utf8')
        log = BlendLog()
        logging.getLogger('lmcache.v1.compute.blend.blender').addHandler(log)
        original_output = processor.process_outputs
        original_qkv = blender.process_qkv
        original_flex = flex_attn.forward_selected_flex
        ttft, prefill, flex_calls, selected = [], [], [], []
        alternative = None
        oracle = False
        selection_events, gpu_events = [], []
        original_topk = torch.topk

        def observe_output(*positional, **kwargs):
            result = original_output(*positional, **kwargs)
            stats = kwargs['iteration_stats']
            ttft.extend(stats.time_to_first_tokens_iter)
            prefill.extend(req.prefill_time for req in stats.finished_requests)
            return result

        def observe_flex(*positional, **kwargs):
            flex_calls.append(1)
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = original_flex(*positional, **kwargs)
            end.record()
            gpu_events.append((start, end))
            return result

        def observe_qkv(q, k, v, residual, layer, out, meta):
            if blender.document_reuse_mask is None or layer != 1:
                return original_qkv(q, k, v, residual, layer, out, meta)
            if alternative is None:
                result = original_qkv(q, k, v, residual, layer, out, meta)
            else:
                def replace_selection(scores, k):
                    assert scores.ndim == 1
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    indices = torch.tensor(alternative, device=scores.device, dtype=torch.long)
                    if oracle:
                        remaining = scores.clone()
                        remaining[indices] = -torch.inf
                        indices = torch.cat((indices, original_topk(remaining, k - len(alternative)).indices))
                    assert len(indices) == k
                    result = torch.return_types.topk((scores[indices], indices))
                    end.record()
                    selection_events.append((start, end))
                    return result

                with patch.object(torch, 'topk', replace_selection):
                    result = original_qkv(q, k, v, residual, layer, out, meta)
            selected.append(blender.metadata.imp_indices)
            return result

        def request(case, mode, ratio=None, max_tokens=128, ignore_eos=False, io=None):
            nonlocal alternative, oracle
            ttft.clear()
            prefill.clear()
            flex_calls.clear()
            selected.clear()
            gpu_events.clear()
            selection_events.clear()
            log.reset()
            documents = positions((span['start'], span['end']) for span in case['spans'])
            document_set = set(documents)
            evidence = set(positions((fact['start'], fact['end']) for fact in case['evidence'] if fact['retained_count']))
            assert evidence <= document_set
            params = dict(temperature=0, max_tokens=max_tokens, seed=args.seed, ignore_eos=ignore_eos)
            budget = int(len(documents) * ((ratio or 0) / 100))
            alternative = None
            oracle = mode == 'oracle'
            if mode != 'full':
                blender.common_metadata.recomp_ratios[:] = [ratio / 100]
                params['extra_args'] = {'kv_transfer_params': {'lmcache_documents': case['spans']}}
                if mode.startswith('random'):
                    alternative = random.Random(f"{args.seed}:{case['id']}:{mode}").sample(range(len(documents)), budget)
                elif mode == 'uniform':
                    alternative = [(2 * index + 1) * len(documents) // (2 * budget) for index in range(budget)]
                elif oracle:
                    alternative = [i for i, token in enumerate(documents) if token in evidence][:budget]
            torch.cuda.reset_peak_memory_stats()
            if io:
                io.begin()
            started = perf_counter()
            result = llm.generate([{'prompt_token_ids': case['prompt']}], SamplingParams(**params), use_tqdm=False)[0]
            elapsed = (perf_counter() - started) * 1000
            io_metrics = io.end() if io else {}
            output = result.outputs[0]
            if ignore_eos:
                assert len(output.token_ids) == max_tokens
            assert result.prompt_token_ids == case['prompt']
            assert len(ttft) == len(prefill) == 1 and ttft[0] > 0
            if mode != 'full':
                expected_flex_calls = 0 if ratio == 100 else blender.num_layers - 1
                assert len(selected) == 1 and len(flex_calls) == expected_flex_calls
                raw_selection = selected[0].tolist()
                selected_set = set(raw_selection)
                assert len(selected_set) == log.selected_tokens == len(raw_selection)
                assert all(0 <= index < len(case['prompt']) - 1 for index in selected_set)
                assert len(log.docs) == len(case['spans'])
                assert set(range(len(case['prompt']) - 1)) - document_set == selected_set - document_set
                assert len(selected_set & document_set) == budget
                if ratio == 100:
                    assert evidence <= selected_set
                if oracle:
                    assert len(evidence & selected_set) == min(len(evidence), budget)
            else:
                assert not flex_calls and not log.docs
                selected_set = set(range(len(case['prompt'])))
            hits = sum(doc['hit'] for doc in log.docs)
            f1 = f1_score(output.text, case['gold'])
            pred_norm, gold_norm = normalize_answer(output.text), normalize_answer(case['gold'])
            if pred_norm != gold_norm and ({pred_norm, gold_norm} & {'yes', 'no', 'noanswer'}):
                f1 = 0.0
            facts = [dict(fact, selected_count=sum(index in selected_set for index in range(fact['start'], fact['end']))
                          if fact['retained_count'] else 0) for fact in case['evidence']]
            return dict(question_id=case['id'], question_type=case['question_type'], gold_answer=case['gold'],
                        strategy=mode, ratio=ratio, prediction=output.text, token_ids=output.token_ids,
                        em=exact_match(output.text, case['gold']), f1=f1, ttft_ms=ttft[0] * 1000,
                        prefill_ms=prefill[0] * 1000, e2e_ms=elapsed, status='ok',
                        hits=hits, total_docs=len(log.docs), document_tokens=len(documents),
                        selected_document_tokens=len(selected_set & document_set),
                        selected_non_document_tokens=len(selected_set - document_set),
                        selected_pct=100 * len(selected_set & document_set) / len(documents),
                        evidence_tokens=len(evidence), covered_evidence=len(selected_set & evidence),
                        evidence_recall=len(selected_set & evidence) / len(evidence) if evidence else None,
                        evidence_precision=len(selected_set & evidence) / len(selected_set & document_set)
                        if selected_set & document_set else None,
                        documents=log.docs.copy(), blend_host_ms=log.blend_ms, flex_calls=len(flex_calls),
                        flex_attention_event_span_ms=sum(a.elapsed_time(b) for a, b in gpu_events),
                        selection_event_span_ms=sum(a.elapsed_time(b) for a, b in selection_events),
                        oracle_non_evidence_fill=budget-len(evidence & selected_set) if oracle else None,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        E=sorted(evidence), S=sorted(selected_set & document_set), D=case['spans'],
                        forced=sorted(selected_set - document_set), facts=facts, **io_metrics)

        with (patch.object(processor, 'process_outputs', observe_output),
              patch.object(blender, 'process_qkv', observe_qkv),
              patch.object(flex_attn, 'forward_selected_flex', observe_flex),
              args.output.joinpath('rows.jsonl').open('w', encoding='utf8') as stream,
              args.output.joinpath('failures.log').open('w', encoding='utf8') as failures):
            rng = random.Random(args.seed)
            warmed = set()
            from io_probe import residency
            for index, case in enumerate(cases, 1):
                try:
                    request(case, 'blend', 0, 1)
                    shape = len(case['prompt'])
                    if shape not in warmed:
                        for ratio in RATIOS:
                            request(case, 'blend', ratio, 1)
                        request(case, 'full', max_tokens=1)
                        warmed.add(shape)
                    files = sorted(store.directory.glob('*.pt'))
                    assert len(files) == 3
                    pages = residency(files, 'hot')
                    assert all(file['pages'] == file['resident'] for file in pages)
                except Exception:
                    print(case['id'], 'prebuild/warmup', traceback.format_exc(), file=failures, flush=True)
                    log_row(stream, dict(question_id=case['id'], status='prebuild_failed'))
                    raise
                modes = [('full', None), ('blend', 50), ('blend', 100)]
                modes.extend((mode, ratio) for ratio in (15, 20)
                             for mode in ('blend', 'oracle', 'random_1', 'random_2', 'random_3', 'uniform'))
                if args.mode == 'smoke':
                    modes = [('full', None), ('blend', 100), ('blend', 15), ('oracle', 15), ('oracle', 20)]
                else:
                    rng.shuffle(modes)
                answers = {}
                for mode, ratio in modes:
                    try:
                        row = request(case, mode, ratio)
                        assert mode == 'full' or row['hits'] == 3
                        log_row(stream, row)
                        answers[(mode, ratio)] = row['token_ids']
                    except Exception:
                        print(case['id'], mode, ratio, traceback.format_exc(), file=failures, flush=True)
                        log_row(stream, dict(question_id=case['id'], strategy=mode, ratio=ratio, status='failed'))
                        raise
                print(f"PROGRESS {index}/{len(cases)} {case['id']} full_100_identical="
                      f"{answers.get(('full', None)) == answers.get(('blend', 100))}", flush=True)
                for path in store.directory.glob('*.pt'):
                    path.unlink()
    finally:
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['smoke', 'quality'])
    parser.add_argument('--output', required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--count', required=True, type=int)
    parser.add_argument('--seed', default=312, type=int)
    run(parser.parse_args())
