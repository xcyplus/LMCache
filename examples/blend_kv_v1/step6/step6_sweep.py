# SPDX-License-Identifier: Apache-2.0
"""Run Step 6 single-request experiments against the locked Phase 3 driver."""

import os
from pathlib import Path
import sys


from step6_sweep_support import replace_once as install


path = Path(os.environ["STEP6_REPO"]) / "examples/blend_kv_v1/phase3_sweep.py"
sys.path.insert(0, str(path.parent))
source = path.read_text()
source = install(source, "    import torch\n", """    import torch
    from step6_checks import AttentionCheck, error, timed_calls
    from step6_gpu import BoardMemorySampler, board_memory_used
    from step6_workload import build_cases
    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.accumulated_recompile_limit = 4096
    phase = os.environ['STEP6_PHASE']
    lengths = [int(length) for length in os.environ['STEP6_LENGTHS'].split(',')]
    gpu_memory_fraction = float(os.environ.get('STEP6_GPU_MEMORY_FRACTION', '0.65'))
""")
source = install(source, "gpu_memory_utilization=0.8", "gpu_memory_utilization=gpu_memory_fraction")
source = install(source, """            make_workloads(
                json.loads(args.data.read_text(encoding="utf8")),
                llm.get_tokenizer(),
                args.cases,
                args.seed,
            )""", """            build_cases(
                json.loads(args.data.read_text(encoding='utf8')),
                llm.get_tokenizer(), lengths, args.cases, args.seed,
            )""")
source = install(source, '        processor = llm.llm_engine.output_processor', '''        from vllm.distributed.kv_transfer import get_kv_transfer_group
        store = get_kv_transfer_group()._lmcache_engine.document_kv_store
        store.verify_checksum = False
        attention_layers = blender.layerwise_model.lmc_attn_layers
        from lmcache.v1.compute.attention.flash_attn import LMCFlashAttnBackend
        from lmcache.v1.compute.attention import flex_attn
        attention_check = AttentionCheck()
        original_selected = LMCFlashAttnBackend.forward_selected
        save_ms, fsync_ms, mask_host_ms = [], [], []

        def observe_selected(backend, *args):
            return attention_check.compare_output(backend, original_selected, *args)

        processor = llm.llm_engine.output_processor''')
source = install(source, '                "model": args.model,', '''                "model": args.model,
                "phase": phase, "lengths": lengths,
                "gpu_memory_fraction": gpu_memory_fraction,
                "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                "gpu_initial_used_bytes": board_memory_used(),
                "gpu_sample_period_ms": 50,
                "verify_document_read_checksum": store.verify_checksum if store is not None else False,
                "commit": os.environ['STEP6_COMMIT'],''')
source = install(source, '        def request(case, strategy, ratio, max_tokens):', '''        def request(case, strategy, ratio, max_tokens, quality=False):
            assert store.verify_checksum is False
            for layer in attention_layers:
                layer.use_flex_attention = strategy in ('blend', 'cold')
                if strategy.startswith('sdpa_'):
                    layer.selected_query_batch_size = int(strategy.split('_')[1])''')
source = install(source, '                if store is not None:\n                    store.verify_checksum = strategy != "blend_no_checksum"\n', '')
source = install(source, '            params = dict(temperature=0, max_tokens=max_tokens, seed=args.seed)', '''            params = dict(temperature=0, max_tokens=max_tokens, seed=args.seed, ignore_eos=not quality)''')
source = install(source, '            started = perf_counter()', '''            torch.cuda.synchronize()
            save_ms.clear()
            fsync_ms.clear()
            mask_host_ms.clear()
            allocated_before = torch.cuda.memory_allocated()
            reserved_before = torch.cuda.memory_reserved()
            board_before = board_memory_used()
            board_sampler = BoardMemorySampler()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()''')
source = install(source, '            (ttft_value,), (prefill_value,) = ttft, prefill', '''            if not quality:
                assert len(output.token_ids) == max_tokens
            board_peak = board_sampler.close()
            (ttft_value,), (prefill_value,) = ttft, prefill''')
source = install(source, '                "request_ms": elapsed_ms, "documents": blend_log.docs.copy(),', '''                "request_ms": elapsed_ms, "documents": blend_log.docs.copy(),
                "allocated_before_bytes": allocated_before,
                "reserved_before_bytes": reserved_before,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "board_before_bytes": board_before, "board_peak_bytes": board_peak,
                "board_peak_occupancy_pct": 100 * board_peak / torch.cuda.get_device_properties(0).total_memory,
                "save_ms": save_ms.copy(), "fsync_ms": fsync_ms.copy(),
                "block_mask_host_ms": sum(mask_host_ms),
                "phase": phase,''')
source = install(source, '            result = original_qkv(q, k, v, residual, layer_id, attn_output, attn_metadata)', '''            result = original_qkv(q, k, v, residual, layer_id, attn_output, attn_metadata)
            attention_check.capture_kv(layer_id, result, blender.metadata.imp_indices)''')
source = install(source, '            patch.object(processor, "process_outputs", observe_output),', '''            patch.object(processor, "process_outputs", observe_output),
            patch.object(LMCFlashAttnBackend, 'forward_selected', observe_selected),
            patch.object(flex_attn, 'create_block_mask', timed_calls(flex_attn.create_block_mask, mask_host_ms)),
            patch.object(torch, 'save', timed_calls(torch.save, save_ms)),
            patch.object(os, 'fsync', timed_calls(os.fsync, fsync_ms)),''')
start = source.index('            rng = random.Random(args.seed)\n', source.index('        with (\n'))
end = source.index('    finally:\n        LMCacheEngineBuilder.destroy', start)
source = source[:start] + '''            rng = random.Random(args.seed)
            for index, case in enumerate(workloads):
                # Each dedicated namespace is emptied after its final use.
                assert not list(store.directory.glob('*.pt'))
                if phase == 'E':
                    # Compile the corresponding shape in the warm-up run, then rebuild it.
                    request(case, 'blend', 15, 1)
                    for path in store.directory.glob('*.pt'):
                        path.unlink()
                    cold = request(case, 'cold', 15, args.max_new_tokens)
                    assert len(cold['documents']) == 3 and not any(d['hit'] for d in cold['documents'])
                    cold['kv_file_sizes'] = sorted(path.stat().st_size for path in store.directory.glob('*.pt'))
                    stream.write(json.dumps(cold) + '\\n')
                else:
                    request(case, 'blend', 0, 1)
                strategies = {
                    'A1': [('full', None), ('blend', 15)],
                    'D': [('full', None), ('blend', 15), ('sdpa_512', 15), ('sdpa_2048', 15)],
                    'E': [('full', None), ('blend', 15)],
                    'F': [('full', None), *[('blend', ratio) for ratio in args.ratios]],
                }[phase]
                for strategy, ratio in strategies:
                    request(case, strategy, ratio, 1)
                if phase == 'D':
                    engine_core = llm.llm_engine.engine_core.engine_core
                    model = engine_core.model_executor.driver_worker.model_runner.model
                    original_logits = model.compute_logits
                    first_logits = []

                    def capture_logits(*args, **kwargs):
                        logits = original_logits(*args, **kwargs)
                        if not first_logits:
                            first_logits.append(logits[-1].detach().float().cpu())
                        return logits

                    attention_check.mode = 'record'
                    request(case, 'sdpa_2048', 15, 1)
                    attention_check.mode = 'compare'
                    with patch.object(model, 'compute_logits', capture_logits):
                        request(case, 'blend', 15, 1)
                        flex_logits = first_logits.pop()
                        attention_check.mode = None
                        request(case, 'full', None, 1)
                        full_logits = first_logits.pop()
                    attention_check.mode = None
                    assert len(attention_check.records) == blender.num_layers
                    (args.output / 'layer_checks.json').write_text(json.dumps(attention_check.records, indent=2))
                    logits_error = error(flex_logits, full_logits)
                    logits_error['top1_equal'] = flex_logits.argmax().item() == full_logits.argmax().item()
                    (args.output / 'logits_check.json').write_text(json.dumps(logits_error, indent=2))
                    attention_check.kv.clear()
                repeats = args.repeats if phase != 'A1' or case['group'] == '4096' else max(1, args.repeats // 2)
                for repeat in range(repeats):
                    rng.shuffle(strategies)
                    for strategy, ratio in strategies:
                        row = request(case, strategy, ratio, args.max_new_tokens)
                        assert all(doc['hit'] for doc in row['documents'])
                        row['repeat'] = repeat
                        if repeat == 0 and phase in ('A1', 'F', 'D'):
                            quality = request(case, strategy, ratio, args.max_new_tokens, quality=True)
                            row.update(quality_em=quality['em'], quality_f1=quality['f1'],
                                       quality_text=quality['text'], quality_token_ids=quality['token_ids'])
                        stream.write(json.dumps(row, ensure_ascii=False) + '\\n')
                        stream.flush()
                        print('ROW', phase, index + 1, case['group'], strategy, ratio, round(row['ttft_ms'], 1), flush=True)
                for path in store.directory.glob('*.pt'):
                    path.unlink()
''' + source[end:]

exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
