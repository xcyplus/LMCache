# SPDX-License-Identifier: Apache-2.0
"""Register the loaded vLLM model for in-worker document prefill."""

from vllm.v1.worker.gpu_worker import Worker

from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.compute.models.utils import VLLMModelTracker


class DocumentKVWorker(Worker):
    def load_model(self) -> None:
        super().load_model()
        VLLMModelTracker.register_model(ENGINE_NAME, self.get_model())
