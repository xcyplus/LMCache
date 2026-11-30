"""Compare the existing mmap reader against an explicit, aligned O_DIRECT reader."""

import ctypes
from contextlib import ExitStack
import fcntl
import io
import mmap
import os
from pathlib import Path
import random
import resource
from time import perf_counter
import traceback
from unittest.mock import patch

from run import log_row

PAGE = mmap.PAGESIZE
DEVICES = ('md0', 'nvme1n1', 'nvme2n1')
LIBC = ctypes.CDLL(None, use_errno=True)


def residency(paths, advice=None):
    result = []
    for path in paths:
        with path.open('rb') as file:
            size = path.stat().st_size
            if advice == 'hot':
                while file.read(8 * 1024 * 1024):
                    pass
            elif advice == 'cold':
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            count = (size + PAGE - 1) // PAGE
            stats = (ctypes.c_ubyte * count)()
            with mmap.mmap(file.fileno(), size, access=mmap.ACCESS_COPY) as mapping:
                address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping))
                if LIBC.mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), stats):
                    raise OSError(ctypes.get_errno(), 'mincore')
            result.append(dict(pages=count, resident=sum(value & 1 for value in stats)))
    return result


def snapshot():
    disk = {}
    for line in Path('/proc/diskstats').read_text().splitlines():
        fields = line.split()
        if fields[2] in DEVICES:
            disk[fields[2]] = [int(fields[3]), int(fields[5]) * 512, int(fields[6])]
    assert set(disk) == set(DEVICES), disk
    proc = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return disk, int(proc['read_bytes']), usage.ru_majflt, usage.ru_minflt


def measure_buffered_touch(paths, advice):
    before = residency(paths, advice)
    device_before = snapshot()
    open_map_ms = 0.0
    touch_ms = 0.0
    for path in paths:
        started = perf_counter()
        with path.open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
            mapped = perf_counter()
            pages = mapping[::PAGE]
            touch_ms += 1000 * (perf_counter() - mapped)
            open_map_ms += 1000 * (mapped - started)
            assert len(pages) == (len(mapping) + PAGE - 1) // PAGE
    device_after = snapshot()
    after = residency(paths)
    return dict(residency_before=before, residency_after=after, open_mmap_ms=open_map_ms,
                sequential_page_touch_ms=touch_ms,
                proc_read_bytes=device_after[1] - device_before[1],
                md_read_bytes=device_after[0]['md0'][1] - device_before[0]['md0'][1])


class DirectReader:
    def __init__(self, store):
        self.store = store
        self.records = []

    def load(self, key, tokens):
        import torch

        path = self.store.directory / f'{key}.pt'
        size = path.stat().st_size
        aligned = (size + PAGE - 1) // PAGE * PAGE
        started = perf_counter()
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            assert flags & os.O_DIRECT
            opened = perf_counter()
            with mmap.mmap(-1, aligned) as buffer:
                transfer = perf_counter()
                returned = os.preadv(fd, [buffer], 0)
                read = perf_counter()
                if returned != size:
                    raise OSError(f'O_DIRECT short read {returned}/{size} in {path}')
                with memoryview(buffer) as view:
                    with io.BytesIO(view[:size]) as archive:
                        copied = perf_counter()
                        payload = torch.load(archive, map_location='cpu', weights_only=True)
                        loaded = perf_counter()
        finally:
            os.close(fd)
        assert payload['key'] == key and payload['num_tokens'] == tokens
        layers = payload['layers']
        assert not self.store.verify_checksum
        self.store._validate_layers(layers, tokens)
        self.records.append(dict(fd_flags=flags, logical_bytes=size, requested_bytes=aligned,
                                 returned_bytes=returned, alignment=PAGE, calls=1,
                                 open_ms=1000 * (opened - started),
                                 direct_read_ms=1000 * (read - transfer),
                                 archive_copy_ms=1000 * (copied - read),
                                 deserialize_ms=1000 * (loaded - copied)))
        return layers


class Meter:
    def __init__(self, paths, reader, profile):
        self.paths = paths
        self.reader = reader
        self.profile = profile

    def begin(self):
        self.reader.records.clear()
        self.before = snapshot()
        self.started = perf_counter()

    def end(self):
        elapsed = perf_counter() - self.started
        after = snapshot()
        stats = {device: [b - a for a, b in zip(self.before[0][device], values)]
                 for device, values in after[0].items()}
        proc, major, minor = [b - a for a, b in zip(self.before[1:], after[1:])]
        return dict(device_io=stats, process_read_bytes=proc, major_faults=major, minor_faults=minor,
                    iops=stats['md0'][0] / elapsed, device_mib_s=stats['md0'][1] / elapsed / 2**20,
                    device_read_latency_ms=stats['md0'][2] / stats['md0'][0] if stats['md0'][0] else None,
                    logical_file_bytes=sum(path.stat().st_size for path in self.paths),
                    direct=self.reader.records.copy(), **(self.profile.metrics() if self.profile else {}))


class Profiler:
    def __init__(self, blender, model_runner=None):
        self.blender = blender
        self.model_runner = model_runner
        self.events = []
        self.h2d_host = []
        self.h2d_bytes = 0
        self.mask_host = []

    def __enter__(self):
        import torch
        from lmcache.v1.compute.attention import flex_attn
        from lmcache.v1.compute.attention.flash_attn import LMCFlashAttnBackend
        from lmcache.v1 import gpu_connector

        self.stack = ExitStack()
        orig_copy = torch.Tensor.copy_
        orig_mask = flex_attn.create_block_mask

        def timed(name, func):
            def wrapper(*args, **kwargs):
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                result = func(*args, **kwargs)
                end.record()
                self.events.append((name, start, end))
                return result
            return wrapper

        if self.model_runner:
            execute = self.model_runner.execute_model

            def first_step(*args, **kwargs):
                if self.events:
                    return execute(*args, **kwargs)
                return timed('vllm_prefill_step_event_span', execute)(*args, **kwargs)

            self.stack.enter_context(patch.object(self.model_runner, 'execute_model', first_step))
            return self

        def copy(destination, source, *args, **kwargs):
            if destination.is_cuda and source.device.type == 'cpu' and source.ndim == 2:
                self.h2d_bytes += source.nbytes
                began = perf_counter()
                result = timed('h2d', orig_copy)(destination, source, *args, **kwargs)
                self.h2d_host.append(1000 * (perf_counter() - began))
                return result
            return orig_copy(destination, source, *args, **kwargs)

        def mask(*args, **kwargs):
            started = perf_counter()
            result = timed('mask', orig_mask)(*args, **kwargs)
            self.mask_host.append(1000 * (perf_counter() - started))
            return result

        connector = self.blender.gpu_connector
        for obj, name, fn in (
            (torch.Tensor, 'copy_', copy), (flex_attn, 'create_block_mask', mask),
            (LMCFlashAttnBackend, 'forward_contiguous', timed('attention_full_layer', LMCFlashAttnBackend.forward_contiguous)),
            (flex_attn, '_compiled_flex_attention', timed('attention_selected', flex_attn._compiled_flex_attention)),
            (connector, 'fused_rotary_emb', timed('rope', connector.fused_rotary_emb)),
            (gpu_connector.lmc_ops, 'single_layer_kv_transfer', timed('writeback', gpu_connector.lmc_ops.single_layer_kv_transfer)),
        ):
            self.stack.enter_context(patch.object(obj, name, fn))
        layerwise = self.blender.layerwise_model
        compute = layerwise.compute_layer

        def compute_timed(*args, **kwargs):
            iterator = compute(*args, **kwargs)
            try:
                for _ in range(self.blender.num_layers):
                    timed('gpu_layer_compute', next)(iterator)
                    yield
            finally:
                iterator.close()

        self.stack.enter_context(patch.object(layerwise, 'compute_layer', compute_timed))
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def metrics(self):
        import torch

        torch.cuda.synchronize()
        totals = {}
        for name, start, end in self.events:
            totals[name] = totals.get(name, 0.0) + start.elapsed_time(end)
        return dict(cuda_event_ms=totals, h2d_bytes=self.h2d_bytes,
                    h2d_host_ms=sum(self.h2d_host), mask_host_ms=sum(self.mask_host))


def run_io(args, cases, request, store, blender, model_runner, stream, failures):
    import torch

    warmup_tokens = 1
    scenarios = ('IO-A', 'IO-B', 'IO-C', 'IO-D')
    for case in cases:
        length = case['spans'][0]['end'] - case['spans'][0]['start']
        repetitions = 20 if length == 4096 else 10
        reader = DirectReader(store)
        request(case, 'blend', 15, max_tokens=warmup_tokens)
        control = request(case, 'blend', 15, max_tokens=128, ignore_eos=True)
        request(case, 'full', max_tokens=128, ignore_eos=True)
        document_keys = [store.key(span['document_id'], case['prompt'][span['start']:span['end']])
                         for span in case['spans']]
        files = [store.directory / f'{key}.pt' for key in document_keys]
        direct_error = None
        for key in document_keys:
            try:
                buffered, direct = store.load(key, length), reader.load(key, length)
                assert all(torch.equal(a, b) for a, b in zip(buffered, direct, strict=True))
                del buffered, direct
            except Exception:
                direct_error = traceback.format_exc()
                print(length, 'Direct correctness', direct_error, file=failures, flush=True)
                break
        assert all(path.is_file() for path in files)
        load = store.load

        def trial(scenario, repeat, profile):
            if scenario == 'IO-C' and direct_error:
                return dict(status='blocked', error=direct_error)
            advice = 'hot' if scenario == 'IO-A' else 'cold' if scenario in ('IO-B', 'IO-C') else None
            before = residency(files, advice) if advice else []
            meter = Meter(files if advice else [], reader, profile)
            with patch.object(store, 'load', reader.load if scenario == 'IO-C' else load):
                row = request(case, 'full' if scenario == 'IO-D' else 'blend',
                              None if scenario == 'IO-D' else 15, io=meter, ignore_eos=True)
            after = residency(files) if advice else []
            row.update(residency_before=before, residency_after=after, profile=bool(profile))
            if scenario == 'IO-D':
                return row
            assert row['hits'] == 3 and row['token_ids'] == control['token_ids']
            expected = row['logical_file_bytes']
            md = row['device_io']['md0'][1]
            nvme = sum(row['device_io'][name][1] for name in DEVICES[1:])
            row['nvme_read_bytes'] = nvme
            if scenario == 'IO-A':
                valid = all(item['pages'] == item['resident'] for item in before) and md < expected * 0.05 and row['process_read_bytes'] < expected * 0.01
            else:
                valid = (all(item['resident'] == 0 for item in before) and md >= expected * 0.95 and
                         nvme >= expected * 0.95 and row['process_read_bytes'] >= expected * 0.95)
                if scenario == 'IO-C':
                    valid &= len(row['direct']) == 3 and all(item['resident'] == 0 for item in after)
            if not valid:
                row['status'] = 'invalid_cache_or_device_evidence'
            return row

        def record(scenario, repeat, profiling=False):
            try:
                if profiling:
                    with Profiler(blender, model_runner if scenario == 'IO-D' else None) as profile:
                        row = trial(scenario, repeat, profile)
                    if scenario in ('IO-A', 'IO-B'):
                        row['buffered_sequential_probe'] = measure_buffered_touch(
                            files, 'hot' if scenario == 'IO-A' else 'cold')
                else:
                    row = trial(scenario, repeat, None)
            except Exception:
                error = traceback.format_exc()
                print(length, repeat, scenario, error, file=failures, flush=True)
                row = dict(status='failed', error=error)
            log_row(stream, dict(row, scenario=scenario, repeat=repeat, document_tokens_each=length, profile=profiling))
            print('IO', length, repeat, scenario, row['status'], row.get('ttft_ms'), flush=True)
            return row['status']

        rng = random.Random(args.seed)
        successes = dict.fromkeys(scenarios, 0)
        blocked = set()
        for repeat in range(repetitions * 2):
            order = [scenario for scenario in scenarios if successes[scenario] < repetitions and scenario not in blocked]
            if not order:
                break
            rng.shuffle(order)
            for scenario in order:
                status = record(scenario, repeat)
                successes[scenario] += status == 'ok'
                if status == 'blocked':
                    blocked.add(scenario)
        for scenario in scenarios:
            record(scenario, repeat + 1, profiling=True)
