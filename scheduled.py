"""Request-local experimental sparse forward with explicit layer inputs."""

from time import perf_counter
from unittest.mock import patch
from contextlib import ExitStack

import torch
from torch.nn.attention.flex_attention import create_block_mask

from lmcache.v1.compute.attention.metadata import LMCFlashAttnMetadata


from lmcache.v1.compute.attention import flex_attn
from lmcache.v1 import gpu_connector

VARIANTS = ('baseline', 'no_commit', 'reuse', 'score16', 'score8', 'early16', 'early8',
            'packed', 'packed_async', 'pinned_cache')


def eager_block_mask(*args, **kwargs):
    kwargs['_compile'] = False
    return create_block_mask(*args, **kwargs)


class ScheduledForward:
    def __init__(self, blender):
        self.blender = blender
        self.model = blender.layerwise_model
        self.original_compute = self.model.compute_layer
        self.original_blend = blender.blend_documents
        self.mode = None
        self.boundaries = {}
        self.capture_case = None
        self.layers = set()
        self.stage = None
        self.scores = None
        self.elapsed = []
        self.work = []
        self.reference = None
        self.errors = []
        self.events = []
        self.variant = 'baseline'
        self.profile = False
        self.audit = False
        from packed_connector import PackedLoading
        self.packed = PackedLoading(self)

    def configure(self, mode, layers=()):
        self.mode = mode
        self.layers = set(layers)
        self.stage = None
        self.scores = None
        self.elapsed.clear()
        self.work.clear()
        self.errors.clear()
        self.events.clear()
        self.detail = []
        self.snapshots = []
        self.retained_bytes = 0
        self.temporary_peak_bytes = 0
        self.memory = {}
        self.audit_layers = {}
        self.h2d_bytes = 0
        self.packed_h2d_bytes = 0
        self.pinned_bytes = 0

    def profile_clock(self):
        return perf_counter() if self.profile else None

    def record_host(self, label, when):
        if when is not None:
            self.snapshots.append((self.stage, label, 1000*(perf_counter()-when)))

    def timed(self, name, call, *args, **kwargs):
        if not self.profile:
            return call(*args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = call(*args, **kwargs)
        end.record()
        self.detail.append((self.stage, name, start, end))
        return result

    @torch.inference_mode()
    def blend(self, tokens, documents, store, request_id, **kwargs):
        if self.mode != 'prophet':
            return self.original_blend(tokens, documents, store, request_id, **kwargs)
        connector = self.blender.gpu_connector
        get_kv = connector.get_kv
        kernel = gpu_connector.lmc_ops.single_layer_kv_transfer
        retain = self.variant not in ('baseline', 'no_commit')
        keep = {}
        self.memory['request_before'] = torch.cuda.memory_allocated()
        original_load = store.load
        original_copy = torch.Tensor.copy_
        rotary = connector.fused_rotary_emb or self.model.fused_rotary_emb

        def load(*args, **kwargs):
            before = perf_counter()
            result = original_load(*args, **kwargs)
            self.snapshots.append((self.stage, 'mmap_load_host', 1000 * (perf_counter() - before)))
            return result

        def copy(destination, source, *args, **kwargs):
            if destination.is_cuda and source.device.type == 'cpu':
                self.h2d_bytes += source.nbytes
                return self.timed('h2d', original_copy, destination, source, *args, **kwargs)
            return original_copy(destination, source, *args, **kwargs)

        def capture(layer):
            holder = connector.buffer_mapping[layer].tensor
            keep[layer] = self.timed('retain_d2d', torch.clone, holder)
            return get_kv(layer)

        working = None

        def working_kv(layer):
            nonlocal working
            if working is None:
                working = torch.empty_like(keep[layer])
            self.timed('restore_d2d', working.copy_, keep[layer])
            return working[0], working[1]

        def commit(*args, **kw):
            if self.stage == 'score' and self.variant != 'baseline':
                return None
            return self.timed('paged_writeback', kernel, *args, **kw)

        with ExitStack() as stack:
            stack.enter_context(patch.object(gpu_connector.lmc_ops, 'single_layer_kv_transfer', commit))
            if self.profile:
                stack.enter_context(patch.object(store, 'load', load))
                stack.enter_context(patch.object(torch.Tensor, 'copy_', copy))
                stack.enter_context(patch.object(connector, 'fused_rotary_emb',
                                                 lambda *a: self.timed('rope_relocate', rotary, *a)))
            self.stage = 'score'
            before = perf_counter()
            with ExitStack() as score_stack:
                score_stack.enter_context(patch.object(connector, 'get_kv', capture if retain else get_kv))
                if self.variant.startswith('packed') or self.variant == 'pinned_cache':
                    score_stack.enter_context(patch.object(connector, 'batched_to_gpu', self.packed.load))
                self.original_blend(tokens, documents, store, request_id, **kwargs)
            self.elapsed.append(1000 * (perf_counter() - before))
            self.memory['pass1_end'] = torch.cuda.memory_allocated()
            self.memory['pass1_peak'] = torch.cuda.max_memory_allocated()
            self.stage = 'apply'
            budget = int(self.scores.numel() * self.blender.common_metadata.recomp_ratios[0])
            self.ranking = self.timed('topk', torch.topk, self.scores, budget).indices
            before = perf_counter()
            if not retain:
                self.original_blend(tokens, documents, store, request_id, **kwargs)
            else:
                assert len(keep) == self.blender.num_layers
                self.retained_bytes = sum(x.nbytes for x in keep.values())
                n = len(tokens) - 1
                slots = kwargs['slot_mapping'][:n]
                assert slots.numel() == n
                mask = torch.zeros(n, dtype=torch.bool, device=slots.device)
                for doc in documents:
                    mask[doc.start:min(doc.end, n)] = True
                self.blender.document_reuse_mask = mask
                executor = self.compute(tokens[:n])
                try:
                    with patch.object(connector, 'get_kv', working_kv):
                        for layer in range(self.blender.num_layers):
                            next(executor)
                            commit(working, connector.kvcaches[layer][0], connector.kvcaches[layer][1], slots, False, False)
                    self.temporary_peak_bytes = self.retained_bytes + working.nbytes
                    self.memory['pass2_end'] = torch.cuda.memory_allocated()
                finally:
                    try:
                        executor.close()
                    finally:
                        self.blender.metadata.clean()
                        self.blender.document_reuse_mask = None
                        keep.clear()
                        working = None
            self.elapsed.append(1000 * (perf_counter() - before))
        self.memory['after_release'] = torch.cuda.memory_allocated()

    def capture_boundaries(self, case, layers):
        self.boundaries.clear()
        wanted = set(layers)
        for slot, span in enumerate(case['spans']):
            token_ids = torch.tensor(case['prompt'][span['start']:span['end']], device='cuda')
            states = {}
            step = 0

            def capture(module, args):
                nonlocal step
                if step in wanted:
                    states[step] = tuple(tensor.detach().cpu() for tensor in args)
                step += 1

            with torch.inference_mode():
                hooks = [layer.input_layernorm.register_forward_pre_hook(capture)
                         for layer in self.model.vllm_model.model.layers]
                try:
                    for _ in self.original_compute(token_ids, capture_kv=lambda k, v: None):
                        pass
                finally:
                    for hook in hooks:
                        hook.remove()
            self.boundaries[slot] = states
        self.capture_case = case['spans']

    def compute(self, input_ids, capture_kv=None):
        if not self.mode or capture_kv is not None:
            yield from self.original_compute(input_ids, capture_kv=capture_kv)
            return
        mask = self.blender.document_reuse_mask
        n = input_ids.numel()
        doc = torch.where(mask)[0]
        free = torch.where(~mask)[0]
        all_positions = torch.arange(n, device=mask.device)
        if self.mode == 'prophet':
            if self.stage == 'score':
                active = free
            else:
                active = torch.cat((free, doc[self.ranking])).sort().values
        elif self.mode == 'dense' or 0 in self.layers:
            active = all_positions
        else:
            active = free
        previous = active
        block_masks = {}
        hidden = self.model.vllm_model.get_input_embeddings(input_ids.to(mask.device)[active])
        residual = None
        scored = self.model.num_layers
        if self.variant.startswith(('score', 'early')):
            scored = int(self.variant[5:])
        score_layers = {(2 * i + 1) * self.model.num_layers // (2 * scored) for i in range(scored)}
        if self.variant.startswith('early'):
            score_layers = set(range(scored))
        for index, layer in enumerate(self.model.vllm_model.model.layers):
            full_k, full_v = self.blender.gpu_connector.get_kv(index)
            if self.stage == 'score' and self.variant.startswith('early') and index >= scored:
                self.blender.metadata.imp_indices = active
                self.work.append((index, 0, 0))
                yield
                continue
            started, ended = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            started.record()
            if self.mode == 'layer':
                active = all_positions if index in self.layers else free
                if active is all_positions and previous is free:
                    h = hidden.new_empty((n, hidden.size(-1)))
                    r = residual.new_empty(h.shape)
                    h[free], r[free] = hidden, residual
                    for slot, span in enumerate(self.capture_case):
                        lo, hi = span['start'], span['end']
                        source_h, source_r = self.boundaries[slot][index]
                        h[lo:hi], r[lo:hi] = source_h, source_r
                    hidden, residual = h, r
                elif active is free and previous is all_positions:
                    hidden, residual = hidden[free], residual[free]
                previous = active

            audit = self.reference is not None and (self.mode == 'dense' or index in self.layers)
            if audit:
                inputs = hidden.clone() if residual is None else hidden.float() + residual.float()
            if residual is None:
                residual = hidden
                norm = layer.input_layernorm(hidden)
            else:
                norm, residual = layer.input_layernorm(hidden, residual)
            attn = layer.self_attn
            qkv, _ = attn.qkv_proj(norm)
            q, k, v = qkv.split((attn.q_size, attn.kv_size, attn.kv_size), dim=-1)
            q, k = attn.rotary_emb(active, q, k)
            full_k[active] = k
            full_v[active] = v
            heads = self.model.vllm_attn_layers[index]
            dim = heads.head_size
            q = q.view(-1, heads.num_heads, dim)
            keys = full_k.view(-1, heads.num_kv_heads, dim)
            values = full_v.view_as(keys)
            backend = self.model.lmc_attn_layers[index]
            if self.mode == 'prophet' and self.stage == 'score' and index in score_layers:
                q_user = q[(active >= self.query_start) & (active < self.query_end)]
                assert q_user.shape[0] > 0
                groups = heads.num_heads // heads.num_kv_heads
                q_grouped = q_user.float().reshape(-1, heads.num_kv_heads, groups, dim)
                dots = self.timed('qk', torch.einsum, 'qhgd,thd->qhgt', q_grouped, keys[doc].float())
                weights = self.timed('softmax', lambda: torch.softmax(dots * backend.vllm_attn_impl.scale, dim=-1))
                layer_scores = self.timed('reduce', weights.mean, dim=(0, 1, 2))
                self.scores = layer_scores if self.scores is None else self.timed('fusion', torch.add, self.scores, layer_scores)
                del weights, dots
            query_len = active.numel()
            loc = lambda length: torch.tensor([0, length], dtype=torch.int32, device=q.device)
            metadata = LMCFlashAttnMetadata(loc(query_len), loc(n)[1:], loc(n), query_len, n)
            metadata.selected_block_masks = block_masks
            out = torch.empty_like(q)
            if query_len == n:
                out = backend.forward_contiguous(q, keys, values, out, metadata)
            else:
                with patch.object(flex_attn, "create_block_mask", eager_block_mask):
                    out = self.timed('query_attention', backend.forward_selected, q, keys, values, out, active, metadata)
            if self.audit and self.mode == 'prophet':
                # Sample the full layer deterministically, including both reused and updated KV.
                sample = torch.arange(0, n, max(1, n // 32), device=q.device)[:32]
                if self.stage == 'apply':
                    self.audit_layers[index] = torch.cat((full_k[sample].flatten(), full_v[sample].flatten(),
                                                          out[:min(8, len(out))].flatten())).detach().cpu()
            if audit:
                self.observe(index, active, doc, inputs, out, k, v)
            hidden, _ = attn.o_proj(out.flatten(1))
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            hidden = layer.mlp(hidden)
            ended.record()
            self.events.append((started, ended))
            self.work.append((index, query_len, query_len - free.numel()))
            self.blender.metadata.imp_indices = active
            yield

    def observe(self, index, active, doc, inputs, attention, key, value):
        if self.mode not in ('dense', 'layer') or active.numel() == 0:
            return
        if self.mode == 'layer' and index not in self.layers:
            return
        chosen = doc[::max(1, doc.numel() // 64)][:64]
        # Dense/reference and selected layer both process the entire prefix.
        assert inputs.shape[0] == active.numel() and active[chosen].equal(chosen)
        tensors = {'input': inputs, 'attention': attention, 'key': key, 'value': value}
        if self.mode == 'dense':
            self.reference[index] = {name: tensor[chosen].float().cpu() for name, tensor in tensors.items()}
        else:
            record = {'layer': index, 'document_positions_sampled': chosen.numel()}
            for name, tensor in tensors.items():
                actual = tensor[chosen].float().cpu()
                expected = self.reference[index][name]
                record[name + '_relative_rms'] = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
            self.errors.append(record)
