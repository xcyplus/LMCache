# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import time
from typing import Optional

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.compute.blend.metadata import LMCBlendCommonMetadata, LMCBlendMetadata
from lmcache.v1.compute.models.utils import infer_model_from_vllm
from lmcache.v1.document_kv import DocumentKVStore, DocumentSpan, TimedDocumentLoad
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

logger = init_logger(__name__)


class LMCBlender:
    """
    Cache-blender backend for LMCache.
    This backend uses the Blender implementation for efficient blending computation.
    """

    def __init__(
        self,
        cache_engine,
        gpu_connector,
        vllm_model,
    ):
        self.cache_engine = cache_engine
        self.gpu_connector = gpu_connector

        self.layerwise_model = infer_model_from_vllm(vllm_model, self)

        # TODO: remove this hardcode
        self.num_layers = len(vllm_model.model.layers)

        # Blend recompute ratio: read from env (LMCACHE_BLEND_RECOMPUTE_RATIO)
        # to support ablation (15% vs 20% etc.). Defaults to 0.15 (CacheBlend).
        _blend_ratio = float(os.environ.get("LMCACHE_BLEND_RECOMPUTE_RATIO", "0.15"))
        self.common_metadata = LMCBlendCommonMetadata(
            check_layers=[1],
            recomp_ratios=[_blend_ratio],
            thresholds=None,
        )
        logger.info(f"LMCBlender initialized with blend_recompute_ratio={_blend_ratio}")

        # This will be set during the blending process
        self.metadata = LMCBlendMetadata(
            imp_indices=None,
            attn_mask=None,
            positions=None,
        )
        self.document_reuse_mask: Optional[torch.Tensor] = None

    def _load_document(
        self,
        document_tokens: torch.Tensor,
        store: DocumentKVStore,
        key: str,
        request_id: str,
        loaded: TimedDocumentLoad | None = None,
    ) -> list[torch.Tensor]:
        if loaded is None:
            loaded = store.timed_load(key, len(document_tokens))
        layers, read_seconds = loaded
        hit = layers is not None
        prefill_seconds = write_seconds = 0.0
        if layers is None:
            captured = []

            def capture_kv(k: torch.Tensor, v: torch.Tensor) -> None:
                captured.append(torch.stack((k, v)).cpu())

            started = time.perf_counter()
            for _ in self.layerwise_model.compute_layer(
                document_tokens, capture_kv=capture_kv
            ):
                pass
            prefill_seconds = time.perf_counter() - started
            started = time.perf_counter()
            store.save(key, len(document_tokens), captured)
            write_seconds = time.perf_counter() - started
            layers = captured

        logger.info(
            "DocCache req=%s key=%s hit=%s read_ms=%.2f prefill_ms=%.2f write_ms=%.2f",
            request_id,
            key,
            hit,
            read_seconds * 1000,
            prefill_seconds * 1000,
            write_seconds * 1000,
        )
        return layers

    def _prepare_documents(
        self, inputs: dict[str, torch.Tensor], store: DocumentKVStore, request_id: str
    ) -> dict[str, list[torch.Tensor]]:
        if store.load_workers == 1 or len(inputs) == 1:
            return {
                key: self._load_document(tokens, store, key, request_id)
                for key, tokens in inputs.items()
            }
        sizes = {key: len(tokens) for key, tokens in inputs.items()}
        if store.overlap_prefill:
            sizes = {key: size for key, size in sizes.items() if store.has_file(key)}
        with store.parallel_loads(sizes) as loads:
            # Keep GPU work on the model stream. Only disk reads and validation
            # run on background threads, so independent prefills can overlap them.
            prepared = {
                key: self._load_document(tokens, store, key, request_id)
                for key, tokens in inputs.items()
                if key not in loads
            }
            resolved = {key: future.result() for key, future in loads.items()}
            prepared.update(
                (key, self._load_document(inputs[key], store, key, request_id, loaded))
                for key, loaded in resolved.items()
            )
            return prepared

    @torch.inference_mode()
    def blend_documents(
        self,
        tokens: torch.Tensor,
        documents: tuple[DocumentSpan, ...],
        store: DocumentKVStore,
        request_id: str,
        **kwargs,
    ) -> None:
        """Load independent KV and adapt all spans in one request prefix."""
        prefix_length = len(tokens) - 1
        inputs: dict[str, torch.Tensor] = {}
        keys = []
        for document in documents:
            document_tokens = tokens[document.start : document.end]
            key = store.key(document.document_id, document_tokens.tolist())
            inputs.setdefault(key, document_tokens)
            keys.append(key)
        by_key = self._prepare_documents(inputs, store, request_id)
        starts, ends, sources = [], [], []
        for document, key in zip(documents, keys, strict=True):
            end = min(document.end, prefix_length)
            if document.start < end:
                starts.append(document.start)
                ends.append(end)
                sources.append((by_key[key], torch.arange(end - document.start)))

        started = time.perf_counter()
        mask = torch.zeros(
            prefix_length, dtype=torch.bool, device=kwargs["slot_mapping"].device
        )
        for start, end in zip(starts, ends, strict=True):
            mask[start:end] = True
        consumer = self.gpu_connector.batched_to_gpu(
            starts, ends, blend_token_range=(0, prefix_length), **kwargs
        )
        executor = self.layerwise_model.compute_layer(tokens[:prefix_length])
        self.document_reuse_mask = mask
        try:
            next(consumer)
            for layer_id in range(self.num_layers):
                memory_objects = []
                for layers, positions in sources:
                    tensor = layers[layer_id][:, : positions.numel()].contiguous()
                    metadata = MemoryObjMetadata(
                        shape=tensor.shape,
                        dtype=tensor.dtype,
                        address=0,
                        phy_size=tensor.nbytes,
                        ref_count=1,
                        fmt=MemoryFormat.KV_2TD,
                    )
                    metadata.old_positions = positions
                    memory_objects.append(TensorMemoryObj(tensor.flatten(), metadata))
                consumer.send(memory_objects)
                next(executor)
            next(consumer)
            recomputed = self.metadata.imp_indices.numel()
        finally:
            try:
                consumer.close()
            finally:
                try:
                    executor.close()
                finally:
                    self.metadata.clean()
                    self.document_reuse_mask = None
        logger.info(
            "DocCache req=%s spans=%d unique_docs=%d blend_ms=%.2f selected_tokens=%d",
            request_id,
            len(documents),
            len(by_key),
            (time.perf_counter() - started) * 1000,
            recomputed,
        )

    def process_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata,
    ):
        logger.debug(f"Blender is processing KV for layer {layer_id}")

        # If this layer is not in buffer_mapping (e.g., cache miss / empty
        # retrieve keys), skip blending and use vllm's freshly computed KV.
        # This happens when refresh_article removed stale chunks but no
        # cached chunks match the new document content.
        if layer_id not in self.gpu_connector.buffer_mapping:
            logger.debug(
                f"Layer {layer_id} not in buffer_mapping, skipping blend"
            )
            if attn_output is None:
                attn_output = torch.empty(
                    q.shape, dtype=q.dtype, device=q.device,
                )
            return q, k, v, residual, attn_output, attn_metadata

        old_k, old_v = self.gpu_connector.get_kv(layer_id)

        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )

        # perform positional encoding
        if self.metadata.positions is None:
            self.metadata.positions = torch.arange(
                q.shape[0], device=q.device, dtype=torch.int64
            )
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)

        if layer_id in self.common_metadata.check_layers:
            diff_k = torch.sum(
                (k.to(torch.float32) - old_k.to(torch.float32)) ** 2, dim=[1]
            )
            total_len = diff_k.shape[0]

            # TODO(Jiayi): remove `[0]` hardcode
            topk_num = int(total_len * self.common_metadata.recomp_ratios[0])

            if self.document_reuse_mask is None:
                top_indices = torch.topk(diff_k, k=topk_num).indices
            else:
                reusable = torch.where(self.document_reuse_mask)[0]
                required = torch.where(~self.document_reuse_mask)[0]
                count = int(len(reusable) * self.common_metadata.recomp_ratios[0])
                if len(required) == 0:
                    count = max(1, count)
                selected = reusable[torch.topk(diff_k[reusable], k=count).indices]
                top_indices = torch.cat((required, selected))
                topk_num = len(top_indices)
            top_indices, _ = torch.sort(top_indices)

            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]

            logger.debug(f"Picking indices: {top_indices}")
            self.metadata.imp_indices = top_indices
            self.metadata.positions = self.metadata.positions[top_indices]
            attn_output = attn_output[:topk_num]

            attn_metadata.max_query_len = topk_num
            attn_metadata.query_start_loc = torch.tensor(
                [0, topk_num], dtype=torch.int32, device=q.device
            )

        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata
        else:
            if self.document_reuse_mask is not None:
                # This layer already projected every token. Keep its native
                # values in the request buffer, including the keys whose RoPE
                # relocation would otherwise add round-off.
                old_k.copy_(k)
                old_v.copy_(v)
            return q, k, v, residual, attn_output, attn_metadata

    # NOTE(Jiayi): Exposing this `blend_layer` interface as we might
    # want to ochestrate the blending process elsewhere
    def blend_layer(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform layerwiese retrieve + blending.
        """

        # TODO(Jiayi): store is currently not included in this function

        layerwise_model_executor = self.layerwise_model.compute_layer(tokens)
        layerwise_retriever = self.cache_engine.retrieve_layer(tokens, mask, **kwargs)

        next(layerwise_retriever)
        yield

        for i in range(self.num_layers):
            next(layerwise_retriever)
            next(layerwise_model_executor)
            yield

        next(layerwise_retriever)

        self.metadata.clean()
        yield

    def blend(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform blending for the given tokens.
        """
        layerwise_blender = self.blend_layer(tokens, mask, **kwargs)

        for i in range(self.num_layers + 2):
            next(layerwise_blender)
