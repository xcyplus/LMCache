# SPDX-License-Identifier: Apache-2.0
"""Document identity and persistent KV from an independent prefill."""

from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import json
import os

import torch


DOCUMENT_KV_DIR_ENV = "LMCACHE_DOCUMENT_KV_DIR"
DOCUMENT_KV_VERSION_ENV = "LMCACHE_DOCUMENT_KV_MODEL_VERSION"
DOCUMENT_KV_PARAMS = "lmcache_document"
DOCUMENTS_KV_PARAMS = "lmcache_documents"
DOCUMENT_KV_HASH_WORKERS_ENV = "LMCACHE_DOCUMENT_KV_HASH_WORKERS"
DOCUMENT_KV_LOAD_WORKERS_ENV = "LMCACHE_DOCUMENT_KV_LOAD_WORKERS"
DOCUMENT_KV_OVERLAP_PREFILL_ENV = "LMCACHE_DOCUMENT_KV_OVERLAP_PREFILL"
DOCUMENT_KV_SKIP_CHECKSUM_ENV = "LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM"
TimedDocumentLoad = tuple[list[torch.Tensor] | None, float]


@dataclass(frozen=True)
class DocumentSpan:
    document_id: str
    start: int
    end: int

    @classmethod
    def from_metadata(cls, metadata: object, prompt_length: int) -> "DocumentSpan":
        if not isinstance(metadata, dict):
            raise ValueError("lmcache_document must be a mapping")
        document_id = metadata.get("document_id")
        start, end = metadata.get("start"), metadata.get("end")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("lmcache_document requires a nonempty document_id")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= prompt_length
        ):
            raise ValueError("Document span must be nonempty and within the prompt")
        return cls(document_id, start, end)


def parse_document_spans(
    params: Mapping[str, object], prompt_length: int
) -> tuple[DocumentSpan, ...]:
    """Normalize either request format to nonoverlapping spans in prompt order."""
    if DOCUMENTS_KV_PARAMS in params:
        if DOCUMENT_KV_PARAMS in params:
            raise ValueError("Specify either lmcache_documents or lmcache_document")
        metadata = params[DOCUMENTS_KV_PARAMS]
        if not isinstance(metadata, list) or not metadata:
            raise ValueError("lmcache_documents must be a nonempty list")
    elif DOCUMENT_KV_PARAMS in params:
        metadata = [params[DOCUMENT_KV_PARAMS]]
    else:
        return ()

    spans = sorted(
        (DocumentSpan.from_metadata(item, prompt_length) for item in metadata),
        key=lambda span: span.start,
    )
    if any(
        left.end > right.start for left, right in zip(spans, spans[1:], strict=False)
    ):
        raise ValueError("Document spans must not overlap")
    if spans[0].start == prompt_length - 1:
        raise ValueError("Document spans must cover a token before the final token")
    return tuple(spans)


class DocumentKVStore:
    def __init__(
        self,
        directory: str,
        model_identity: str,
        num_layers: int,
        kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_identity = model_identity
        self.num_layers = num_layers
        self.kv_heads = kv_heads
        self.head_size = head_size
        self.dtype = dtype
        self.hash_workers = int(os.environ.get(DOCUMENT_KV_HASH_WORKERS_ENV, "1"))
        if not 1 <= self.hash_workers <= 4:
            raise ValueError(f"{DOCUMENT_KV_HASH_WORKERS_ENV} must be in [1, 4]")
        self.load_workers = int(os.environ.get(DOCUMENT_KV_LOAD_WORKERS_ENV, "1"))
        if not 1 <= self.load_workers <= 4:
            raise ValueError(f"{DOCUMENT_KV_LOAD_WORKERS_ENV} must be in [1, 4]")
        self.overlap_prefill = os.environ.get(DOCUMENT_KV_OVERLAP_PREFILL_ENV) == "1"
        self.verify_checksum = os.environ.get(DOCUMENT_KV_SKIP_CHECKSUM_ENV) != "1"

    def has_file(self, key: str) -> bool:
        try:
            (self.directory / f"{key}.pt").stat()
        except FileNotFoundError:
            return False
        return True

    def key(self, document_id: str, token_ids: list[int]) -> str:
        identity = (
            1,
            self.model_identity,
            self.num_layers,
            self.kv_heads,
            self.head_size,
            str(self.dtype),
            document_id,
            token_ids,
        )
        return sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()

    def _validate_layers(self, layers: object, num_tokens: int) -> None:
        shape = (2, num_tokens, self.kv_heads * self.head_size)
        if not isinstance(layers, list) or len(layers) != self.num_layers:
            raise ValueError("Invalid document KV layer count")
        for tensor in layers:
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != shape
                or tensor.dtype != self.dtype
                or tensor.device.type != "cpu"
                or not tensor.is_contiguous()
            ):
                raise ValueError("Invalid document KV tensor layout")

    def _checksum(
        self, layers: object, num_tokens: int, *, per_layer: bool = False
    ) -> str | list[str]:
        self._validate_layers(layers, num_tokens)
        buffers = []
        for tensor in layers:
            raw_bytes = tensor.detach().view(torch.uint8).numpy()
            buffers.append(memoryview(raw_bytes).cast("B"))
        if per_layer:
            if self.hash_workers == 1:
                return [sha256(buffer).hexdigest() for buffer in buffers]
            with ThreadPoolExecutor(max_workers=self.hash_workers) as pool:
                return [digest.hexdigest() for digest in pool.map(sha256, buffers)]
        digest = sha256()
        for buffer in buffers:
            digest.update(buffer)
        return digest.hexdigest()

    def load(self, key: str, num_tokens: int) -> list[torch.Tensor] | None:
        path = self.directory / f"{key}.pt"
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except FileNotFoundError:
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("key") != key
            or payload.get("num_tokens") != num_tokens
        ):
            raise ValueError(f"Invalid document KV metadata in {path}")
        layers = payload.get("layers")
        if not self.verify_checksum:
            self._validate_layers(layers, num_tokens)
            return layers
        checksum = payload.get("checksum")
        actual = self._checksum(layers, num_tokens, per_layer=isinstance(checksum, list))
        if actual != checksum:
            raise ValueError(f"Document KV checksum mismatch in {path}")
        return layers

    def timed_load(self, key: str, num_tokens: int) -> TimedDocumentLoad:
        started = perf_counter()
        layers = self.load(key, num_tokens)
        return layers, perf_counter() - started

    @contextmanager
    def parallel_loads(
        self, sizes: Mapping[str, int]
    ) -> Iterator[dict[str, Future[TimedDocumentLoad]]]:
        """Bound concurrent mmap validation and join running reads on exit."""
        if not sizes:
            yield {}
            return
        pool = ThreadPoolExecutor(max_workers=min(self.load_workers, len(sizes)))
        try:
            yield {
                key: pool.submit(self.timed_load, key, count)
                for key, count in sizes.items()
            }
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def save(self, key: str, num_tokens: int, layers: list[torch.Tensor]) -> None:
        payload = {
            "key": key,
            "num_tokens": num_tokens,
            "layers": layers,
            "checksum": self._checksum(layers, num_tokens, per_layer=self.hash_workers > 1),
        }
        path = self.directory / f"{key}.pt"
        tmp = NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False)
        temporary_path = Path(tmp.name)
        try:
            with tmp:
                torch.save(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
