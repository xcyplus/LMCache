# SPDX-License-Identifier: Apache-2.0
"""Measure device occupancy using vLLM's bundled NVML binding."""

from functools import lru_cache
from threading import Event, Thread

from vllm.third_party import pynvml


@lru_cache(maxsize=1)
def handle():
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByIndex(0)


def board_memory_used():
    return pynvml.nvmlDeviceGetMemoryInfo(handle()).used


class BoardMemorySampler:
    def __init__(self):
        self.stop = Event()
        self.peak = board_memory_used()
        self.worker = Thread(target=self.sample, daemon=True)
        self.worker.start()

    def sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, board_memory_used())

    def close(self):
        self.stop.set()
        self.worker.join()
        return max(self.peak, board_memory_used())
