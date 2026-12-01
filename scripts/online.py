"""Bind a request's document spans to their exact persisted version."""

from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

from torch.nn.attention import flex_attention
from vllm import SamplingParams

from build import READ_ERRORS, read_kv
from scheduled import eager_block_mask


def generate(client, blender, scheduled, static_store, gate, prompt, spans, *,
             versions=None, max_tokens=8):
    """Use the static path if no version store was requested."""
    arrived = perf_counter()
    with ExitStack() as leases:
        wait_ms = None
        if gate is not None:
            for doc in {span['document_id'] for span in spans}:
                gate.observe(doc)
            wait_ms = leases.enter_context(gate.foreground())
        strategy = 'static_reuse' if versions is None else 'version_reuse'
        cache_state = None
        requested = []
        if versions is not None:
            for span in spans:
                doc, version = span['document_id'], span['version_id']
                ids = prompt[span['start']:span['end']]
                cache_state = versions.state(doc, version)
                try:
                    paths = leases.enter_context(versions.acquire(doc, version, tokens=ids))
                except KeyError:
                    strategy = 'full_request'
                    if cache_state=='READY':
                        cache_state = 'REJECTED_READY'
                    break
                requested.append((static_store.key(doc, ids), paths, len(ids)))
        loaded = {}
        read_bytes = None
        start = perf_counter()
        cache_read_ms = None
        if strategy == 'version_reuse':
            read_bytes = 0
            try:
                for key, paths, count in requested:
                    data, size = read_kv(paths, versions.digests(paths))
                    static_store._validate_layers(data, count)
                    loaded[key] = data
                    read_bytes += size
            except READ_ERRORS:
                strategy, cache_state = 'full_request', 'UNREADABLE'
            cache_read_ms = (perf_counter()-start)*1000
        if strategy == 'version_reuse':
            leases.enter_context(patch.object(static_store, 'load', lambda key, count: loaded[key]))
            leases.enter_context(patch.object(static_store, 'has_file', loaded.__contains__))
        ttft = []
        first = []
        processor = client.llm_engine.output_processor
        original = processor.process_outputs

        def observe(*args, **kwargs):
            output = original(*args, **kwargs)
            stats = kwargs['iteration_stats']
            tokens = stats.time_to_first_tokens_iter if stats is not None else ()
            ttft.extend(tokens)
            if tokens and not first:
                first.append((perf_counter()-arrived)*1000)
            return output

        leases.enter_context(patch.object(processor, 'process_outputs', observe))
        extra = None
        if strategy != 'full_request':
            extra = {'kv_transfer_params': {'lmcache_documents': [
                {k: span[k] for k in ('document_id','start','end')} for span in spans]}}
            scheduled.configure('prophet')
            scheduled.variant = 'reuse'
            leases.enter_context(patch.object(blender, 'blend_documents', scheduled.blend))
            leases.enter_context(patch.object(scheduled.model, 'compute_layer', scheduled.compute))
            leases.enter_context(patch.object(flex_attention, 'create_block_mask', eager_block_mask))
        out = client.generate([{'prompt_token_ids': prompt}],
                              SamplingParams(temperature=0, max_tokens=max_tokens, seed=312,
                                             extra_args=extra), use_tqdm=False)[0]
        assert out.prompt_token_ids == prompt
        return dict(strategy=strategy, cache_state=cache_state, ssd_read_bytes=read_bytes,
                    online_cache_read_ms=cache_read_ms, ttft_ms=first[0] if first else None,
                    foreground_wait_ms=wait_ms, engine_ttft_ms=1000*ttft[0] if ttft else None,
                    request_ms=1000*(perf_counter()-start), output_tokens=list(out.outputs[0].token_ids),
                    output_text=out.outputs[0].text, status='ok')
