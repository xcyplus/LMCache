"""Request-scoped host packing and buffered GPU transfer for the score pass."""

from types import SimpleNamespace

import numpy as np
import torch


class PackedLoading:
    def __init__(self, scheduled):
        self.scheduled = scheduled
        self.host = None
        self.warmed = None
        self.warm_ms = None

    def warm(self, case, store):
        from time import perf_counter

        started = perf_counter()
        n = len(case['prompt']) - 1
        connector = self.scheduled.blender.gpu_connector
        shape = connector.get_shape(n)
        self.warmed = torch.zeros((connector.num_layers, *shape), dtype=connector.dtype, pin_memory=True)
        for span in case['spans']:
            a, b = span['start'], span['end']
            key = store.key(span['document_id'], case['prompt'][a:b])
            layers = store.load(key, b-a)
            assert len(layers) == connector.num_layers
            for layer, payload in enumerate(layers):
                np.copyto(self.warmed[layer, :, a:b].view(torch.uint8).numpy(), payload.view(torch.uint8).numpy())
        self.warm_ms = 1000*(perf_counter()-started)

    def load(self, starts, ends, **kwargs):
        scheduled = self.scheduled
        connector = scheduled.blender.gpu_connector
        connector.initialize_kvcaches_ptr(**kwargs)
        lo, hi = kwargs['blend_token_range']
        assert lo == 0 and not connector.buffer_mapping and connector.cache_positions
        device = kwargs['slot_mapping'].device
        shape = connector.get_shape(hi)
        # This scratch is shared across serial requests. Retained device KV is request-local.
        warm = scheduled.variant == 'pinned_cache'
        if warm:
            assert self.warmed is not None and self.warmed.shape[1:] == shape
            scheduled.pinned_bytes = self.warmed.nbytes
        else:
            elements = 2 * hi * shape[-1]
            if self.host is None or self.host.shape[-1] < elements:
                self.host = torch.empty((2, 2 * max(16384, hi) * shape[-1]), dtype=connector.dtype, pin_memory=True)
                self.host.zero_()
            host = self.host[:, :elements].view(2, *shape)
            scheduled.pinned_bytes = self.host.nbytes
        device_buffers = [torch.empty(shape, dtype=connector.dtype, device=device) for _ in range(2)]
        active = torch.zeros(hi, dtype=torch.bool, device=device)
        old = torch.zeros(hi, dtype=torch.long, device=device)
        for start, end in zip(starts, ends, strict=True):
            active[start:end] = True
            old[start:end] = torch.arange(end-start, device=device)
        position = torch.arange(hi, device=device)
        gaps = torch.where(~active)[0]
        rotary = scheduled.model.fused_rotary_emb
        compute_stream = torch.cuda.current_stream(device)
        load_stream = connector.load_stream
        uploaded = [None, None]
        consumed = [None, None]
        async_wait = warm or scheduled.variant == 'packed_async'
        try:
            for layer in range(connector.num_layers):
                objects = yield
                half = layer % 2
                if async_wait and layer:
                    consumed[1-half] = compute_stream.record_event()
                dst = device_buffers[half]
                if warm:
                    src = self.warmed[layer]
                else:
                    if uploaded[half] is not None:
                        uploaded[half].synchronize()
                    src = host[half]
                    pack_start = scheduled.profile_clock()
                    for a, b, obj in zip(starts, ends, objects, strict=True):
                        # Copy mmap data into pinned memory without dtype conversion.
                        np.copyto(src[:, a:b, :].view(torch.uint8).numpy(), obj.tensor.view(torch.uint8).numpy())
                    scheduled.record_host('pack_pinned', pack_start)
                with torch.cuda.stream(load_stream):
                    if consumed[half] is not None:
                        load_stream.wait_event(consumed[half])
                    scheduled.packed_h2d_bytes += dst.nbytes
                    scheduled.timed('packed_h2d', dst.copy_, src, non_blocking=True)
                    uploaded[half] = load_stream.record_event()
                if async_wait:
                    compute_stream.wait_event(uploaded[half])
                else:
                    torch.cuda.synchronize(device)
                dst[0] = scheduled.timed('rope_relocate', rotary, old, position, dst[0])
                dst[:, gaps] = 0
                connector.buffer_mapping.clear()
                connector.buffer_mapping[layer] = SimpleNamespace(tensor=dst)
            yield
        finally:
            torch.cuda.synchronize(device)
            connector.buffer_mapping.clear()
        yield
