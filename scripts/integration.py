"""Run persisted builds, the refresh worker, and version-aware vLLM requests."""

import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import torch
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group

from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.cache_engine import LMCacheEngineBuilder
from lmcache.v1.compute.blend import LMCBlenderBuilder

from build import build_version, read_kv
from exact_suffix import prefill
from online import generate
from probe import compare
from refresh import Refresh
from scheduled import ScheduledForward
from versions import VersionStore


def edited(ids, index):
    return ids[:index] + [ids[index]+1] + ids[index+1:]


def run(args, client, store, stream):
    def log(case_id, **fields):
        stream.write(json.dumps(dict(case_id=case_id, **fields))+'\n')
        stream.flush()
        print(case_id, fields.get('strategy'), fields.get('status', 'ok'), flush=True)

    case = json.loads(args.cohort.read_text(encoding='utf8'))[0]
    doc = case['spans'][0]
    ids = case['prompt'][doc['start']:doc['end']]
    blender = LMCBlenderBuilder.get(ENGINE_NAME)
    target = blender.layerwise_model
    static = get_kv_transfer_group()._lmcache_engine.document_kv_store
    blender.common_metadata.check_layers[:] = [1]
    blender.common_metadata.recomp_ratios[:] = [.15]
    scheduled = ScheduledForward(blender)

    def build(doc_id, version, tokens, **kwargs):
        store.register(doc_id, version, tokens)
        return build_version(store, target, doc_id, version, **kwargs)

    for repeat in range(3):
        branch = f'smoke-{repeat}'
        log('smoke_seed', strategy='seed', repeat=repeat, **build(branch, '1', ids))
        for label, position in [('head', 0), ('middle', 2048), ('tail', 3840)]:
            new = edited(ids, position)
            incremental = (branch,f'edit-{label}')
            full = (f'{branch}-{label}-full','1')
            # Evict after each independent pair so every suffix compares to the same seed.
            pair = [('full_build', full, False), ('suffix_build', incremental, True)]
            if repeat % 2:
                pair.reverse()
            for strategy, key, prefix in pair:
                log(label, strategy=strategy, repeat=repeat, edit_token=position,
                    **build(*key, new, allow_prefix=prefix))
            for _, key, _ in pair:
                assert store.evict(*key)
        assert store.evict(branch, '1')

    original = ids[:1024]
    changed = edited(original, 512)
    newest = edited(changed, 768)
    doc_id = doc['document_id']
    log('T01_v1', strategy='full_build', **build(doc_id, '1', original))
    log('T01_v2', strategy='suffix_build', **build(doc_id, '2', changed))
    entered, release = Event(), Event()
    delay_once = True

    def refresh_build(d, v):
        nonlocal delay_once
        if delay_once:
            delay_once = False
            def after_first_layer():
                entered.set()
                if not release.wait(30):
                    raise TimeoutError('Foreground did not arrive')
            return build_version(store, target, d, v, first_layer_done=after_first_layer)
        return build_version(store, target, d, v)

    gate = Refresh(store, refresh_build)
    try:
        suffix = case['prompt'][case['spans'][-1]['end']:]
        tokenization = client.get_tokenizer()(
            f"\nQuestion: {case['question']}\nAnswer only with the answer. [/INST]",
            add_special_tokens=False, return_offsets_mapping=True)
        assert tokenization['input_ids'] == suffix
        lo = len('\nQuestion: ')
        hi = lo + len(case['question'])
        query = [i for i, (a,b) in enumerate(tokenization['offset_mapping']) if a < hi and b > lo]
        start = doc['start']
        end = start+len(newest)
        scheduled.query_start, scheduled.query_end = end+query[0], end+query[-1]+1
        spans = [dict(doc, end=end, version_id='3')]
        prompt = case['prompt'][:start] + newest + suffix
        gate.enqueue(doc_id, '3', newest)
        pending = generate(client, blender, scheduled, static, gate, prompt, spans, versions=store)
        assert pending['strategy']=='full_request' and pending['cache_state']=='PENDING'
        log('T05_pending', doc_id=doc_id, version_id='3', **pending)
        gate.start()
        assert entered.wait(10)
        gate.enqueue('cold', '1', original[:256])
        for _ in range(3):
            gate.observe('hot')
        gate.enqueue('hot', '1', original[:256])
        gate.enqueue('hot', '2', changed[:256])
        admissions = []

        def foreground():
            with gate.foreground() as wait_ms:
                state_at_admission = (store.state('hot','2'), store.state(doc_id,'3'))
                out = generate(client, blender, scheduled, static, None, prompt, spans, versions=store)
                admissions.append((wait_ms, state_at_admission, out))

        front = Thread(target=foreground)
        front.start()
        with gate.condition:
            assert gate.condition.wait_for(lambda: gate.waiting==1, 10)
        release.set()
        front.join(120)
        assert admissions
        wait_ms, states, contending = admissions[0]
        assert states == ('PENDING','READY') and contending['strategy']=='version_reuse'
        assert contending['output_tokens']==pending['output_tokens']
        contending['foreground_wait_ms'] = wait_ms
        contending['ttft_ms'] += wait_ms
        log('T07_wait', doc_id=doc_id, version_id='3', **contending)
        assert gate.wait_idle(120)
        assert [r['doc_id'] for r in gate.events if r['status']=='ok'] == [doc_id, 'hot', 'cold']
        assert store.latest('hot')=='2' and store.state('hot','1')=='PENDING'
        for row in gate.events:
            log('T06_refresh', strategy='hotness_refresh', **row)
        assert not store.pins and not store.reservations
        assert store.latest(doc_id)=='3'
        for version, tokens in [('1',original),('2',changed),('3',newest)]:
            with store.acquire(doc_id,version,tokens=tokens) as files:
                rebuilt, _ = read_kv(files,store.digests(files))
            full, _ = prefill(target,tokens)
            layer_errors = compare(torch, rebuilt, full)
            e = max(item[k]['relative_rms'] for item in layer_errors for k in ('k','v'))
            assert e < .02
            log('T01_reloaded', doc_id=doc_id, version_id=version, kv_max_relative_rms=e,
                per_layer=layer_errors, status='ok')
        for version, tokens in [('1',original),('2',changed),('3',newest)]:
            log('T01_independent', strategy='full_build', **build('independent', version, tokens, allow_prefix=False))
        branch_files = {}
        for version in ('1','2','3'):
            with store.acquire(doc_id,version) as paths:
                branch_files.update({p: max(p.stat().st_size, p.stat().st_blocks*512) for p in paths})
        independent = 0
        for version in ('1','2','3'):
            with store.acquire('independent',version) as paths:
                independent += sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in paths)
        log('T01_space', strategy='shared_extents', physical_cache_bytes=sum(branch_files.values()),
            independent_bytes=independent, status='ok')

        online = generate(client, blender, scheduled, static, gate, prompt, spans, versions=store)
        assert online['strategy']=='version_reuse' and len(scheduled.work)==64
        log('T06_post_refresh_hit', doc_id=doc_id, version_id='3', **online)
        # Seed static DocCache from independently prefilled KV of the same version.
        static.save(static.key(doc_id,newest),len(newest),full)
        baseline = generate(client, blender, scheduled, static, None, prompt, spans)
        assert len(scheduled.work)==64 and baseline['output_tokens']==online['output_tokens']
        log('T10_static', doc_id=doc_id, version_id='3', **baseline)
        for repeat in range(3):
            order = (store,None) if repeat % 2 else (None,store)
            for version_store in order:
                result = generate(client, blender, scheduled, static, gate if version_store else None,
                                  prompt, spans, versions=version_store)
                assert result['output_tokens']==baseline['output_tokens'] and len(scheduled.work)==64
                log('T10_warm_online', doc_id=doc_id, version_id='3', repeat=repeat, **result)
        fresh = 'first-visit'
        assert fresh not in gate.requests
        gate.enqueue(fresh,'1',newest)
        assert gate.wait_idle(120) and store.state(fresh,'1')=='READY'
        log('T06_idle_refresh', strategy='hotness_refresh', **gate.events[-1])
        first = generate(client, blender, scheduled, static, gate, prompt,
                         [dict(spans[0], document_id=fresh, version_id='1')], versions=store)
        assert first['strategy']=='version_reuse' and first['output_tokens']==baseline['output_tokens']
        assert len(gate.requests[fresh])==1
        log('T06_first_hit', doc_id=fresh, version_id='1', **first)
        mismatch = generate(client, blender, scheduled, static, gate,
                            case['prompt'][:start]+changed+suffix, spans, versions=store)
        assert mismatch['strategy']=='full_request'
        log('T05_token_mismatch', doc_id=doc_id, version_id='3', **mismatch)
        before = store.physical_bytes()
        with store.acquire(doc_id,'1') as old_paths, store.acquire(doc_id,'2') as next_paths:
            expected_release = sum(max(p.stat().st_size,p.stat().st_blocks*512)
                                   for p in set(old_paths)-set(next_paths))
        assert store.evict(doc_id,'1')
        assert before-store.physical_bytes()==expected_release > 0
        with store.acquire(doc_id,'3',tokens=newest) as paths:
            assert len(paths)==4
        log('T02_delete', strategy='evict_history', released_bytes=before-store.physical_bytes(), status='ok')
        evicted = generate(client, blender, scheduled, static, gate, case['prompt'][:start]+original+suffix,
                           [dict(spans[0], version_id='1')], versions=store)
        assert evicted['strategy']=='full_request' and evicted['cache_state']=='EVICTED'
        log('T05_evicted', doc_id=doc_id, version_id='1', **evicted)
        before = store.physical_bytes()
        store.capacity = before
        with store.acquire(doc_id,'3'):
            result = build('quota','1',original[:512],allow_prefix=False)
            assert result['physical_cache_bytes'] <= before and store.state(doc_id,'3')=='READY'
        log('T09_quota', strategy='lru', quota_bytes=before, **result)
        store.capacity = 3*1024**3
        log('corrupt_seed', strategy='full_build', **build('corrupt','1',original[:512]))
        with store.acquire('corrupt','1') as paths:
            with paths[0].open('r+b') as payload:
                payload.seek(2048)
                byte = payload.read(1)
                payload.seek(2048)
                payload.write(bytes([byte[0]^1]))
        # The checksum catches damage even when the size and tensor metadata are unchanged.
        corrected = build('corrupt','2',edited(original[:512],300))
        assert corrected['prefix_fallback'] and corrected['prefix_tokens']==0
        log('T03_bad_prefix', strategy='full_build_fallback', **corrected)
    finally:
        release.set()
        gate.close()


def main(args):
    args.output.mkdir(parents=True)
    client = LLM(model=args.model, dtype='bfloat16', max_model_len=16384, max_num_batched_tokens=16384,
                 max_num_seqs=1, gpu_memory_utilization=.55, enforce_eager=True, enable_prefix_caching=False,
                 disable_log_stats=False,
                 worker_cls='lmcache.integration.vllm.document_kv_worker.DocumentKVWorker',
                 kv_transfer_config=KVTransferConfig(kv_connector='LMCacheConnectorV1', kv_role='kv_both'))
    store = VersionStore(args.output/'store', args.identity, 3*1024**3)
    try:
        client.generate(['Warm up.'], SamplingParams(temperature=0,max_tokens=1), use_tqdm=False)
        client.llm_engine.stat_logger = None
        with args.output.joinpath('rows.jsonl').open('w', encoding='utf8') as output:
            run(args,client,store,output)
    finally:
        store.close()
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--identity', required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
