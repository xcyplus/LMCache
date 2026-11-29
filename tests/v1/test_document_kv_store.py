# SPDX-License-Identifier: Apache-2.0

import os
from threading import Barrier

import pytest
import torch

from lmcache.v1.document_kv import DocumentKVStore, DocumentSpan, parse_document_spans


@pytest.fixture
def store(tmp_path):
    return DocumentKVStore(str(tmp_path), "model@v1", 2, 2, 3, torch.bfloat16)


@pytest.fixture
def layers():
    return [
        torch.arange(24, dtype=torch.bfloat16).reshape(2, 2, 6) + layer
        for layer in range(2)
    ]


def test_document_identity(store, tmp_path):
    key = store.key("https://doc/A", [10, 11])
    reopened = DocumentKVStore(str(tmp_path), "model@v1", 2, 2, 3, torch.bfloat16)
    new_model = DocumentKVStore(str(tmp_path), "model@v2", 2, 2, 3, torch.bfloat16)
    new_layout = DocumentKVStore(str(tmp_path), "model@v1", 2, 1, 6, torch.bfloat16)
    assert key == reopened.key("https://doc/A", [10, 11])
    assert key != store.key("https://doc/A", [10, 12])
    assert key != store.key("https://doc/B", [10, 11])
    assert key != new_model.key("https://doc/A", [10, 11])
    assert key != new_layout.key("https://doc/A", [10, 11])


def test_reopen_document(store, layers, tmp_path):
    key = store.key("A", [10, 11])
    assert not store.has_file(key)
    assert store.load(key, 2) is None
    store.save(key, 2, layers)
    assert store.has_file(key)
    reopened = DocumentKVStore(str(tmp_path), "model@v1", 2, 2, 3, torch.bfloat16)
    for actual, expected in zip(reopened.load(key, 2), layers, strict=True):
        torch.testing.assert_close(actual, expected)


def test_publish_failure_leaves_no_document(store, layers, tmp_path, monkeypatch):
    key = store.key("A", [10, 11])

    def fail_replace(*args):
        raise OSError("injected SSD write failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected SSD write failure"):
        store.save(key, 2, layers)
    assert not list(tmp_path.iterdir())
    assert store.load(key, 2) is None


def test_invalid_layers_are_not_published(store, layers, tmp_path):
    key = store.key("A", [10, 11])
    with pytest.raises(ValueError, match="layer count"):
        store.save(key, 2, layers[:1])
    assert not list(tmp_path.iterdir())


def test_corrupt_document_is_not_a_miss(store, layers, tmp_path):
    key = store.key("A", [10, 11])
    store.save(key, 2, layers)
    path = tmp_path / f"{key}.pt"
    payload = torch.load(path, weights_only=True)
    payload["layers"][0].zero_()
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.load(key, 2)


def test_parallel_checksum_validates_every_layer(store, layers, tmp_path):
    store.hash_workers = 2
    key = store.key("parallel", [10, 11])
    store.save(key, 2, layers)
    assert len(store.load(key, 2)) == len(layers)
    # A worker using the legacy configuration can still read the new file.
    store.hash_workers = 1
    assert len(store.load(key, 2)) == len(layers)
    path = tmp_path / f"{key}.pt"
    payload = torch.load(path, weights_only=True)
    assert len(payload["checksum"]) == 2
    payload["layers"][1].zero_()
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.load(key, 2)


def test_skip_checksum(store, layers, tmp_path, monkeypatch):
    key = store.key("A", [10, 11])
    store.save(key, 2, layers)
    monkeypatch.setenv("LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM", "1")
    reader = DocumentKVStore(str(tmp_path), "model@v1", 2, 2, 3, torch.bfloat16)

    def unexpected_checksum(*args, **kwargs):
        pytest.fail("Reader hashed the tensor payload")

    monkeypatch.setattr(reader, "_checksum", unexpected_checksum)
    for actual, expected in zip(reader.load(key, 2), layers, strict=True):
        torch.testing.assert_close(actual, expected)

    path = tmp_path / f"{key}.pt"
    payload = torch.load(path, weights_only=True)
    payload["layers"][0] = payload["layers"][0][:, :, :3].contiguous()
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: payload)
    with pytest.raises(ValueError, match="tensor layout"):
        reader.load(key, 2)


def test_parallel_document_reads_overlap_and_propagate_errors(store, monkeypatch):
    store.load_workers = 2
    barrier = Barrier(2, timeout=5)

    def load(key, num_tokens):
        barrier.wait()
        if key == "broken":
            raise OSError("injected disk failure")
        return None

    monkeypatch.setattr(store, "load", load)
    with store.parallel_loads({"miss": 2, "broken": 2}) as reads:
        assert reads["miss"].result()[0] is None
        with pytest.raises(OSError, match="injected"):
            reads["broken"].result()


def test_document_span():
    assert DocumentSpan.from_metadata(
        {"document_id": "A", "start": 2, "end": 5}, 5
    ) == DocumentSpan("A", 2, 5)


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {"document_id": "", "start": 1, "end": 2},
        {"document_id": "A", "start": True, "end": 2},
        {"document_id": "A", "start": -1, "end": 2},
        {"document_id": "A", "start": 3, "end": 3},
        {"document_id": "A", "start": 2, "end": 6},
    ],
)
def test_invalid_document_span(metadata):
    with pytest.raises(ValueError):
        DocumentSpan.from_metadata(metadata, 5)


def test_document_spans_sort_and_keep_repeated_ids():
    spans = parse_document_spans(
        {
            "lmcache_documents": [
                {"document_id": "A", "start": 5, "end": 6},
                {"document_id": "A", "start": 0, "end": 2},
                {"document_id": "B", "start": 2, "end": 3},
            ]
        },
        6,
    )
    assert spans == (
        DocumentSpan("A", 0, 2),
        DocumentSpan("B", 2, 3),
        DocumentSpan("A", 5, 6),
    )


def test_legacy_document_span():
    assert parse_document_spans(
        {"lmcache_document": {"document_id": "A", "start": 0, "end": 3}}, 3
    ) == (DocumentSpan("A", 0, 3),)
    assert parse_document_spans({}, 3) == ()


@pytest.mark.parametrize(
    "params",
    [
        {"lmcache_documents": []},
        {"lmcache_documents": None},
        {"lmcache_documents": {}},
        {"lmcache_documents": [], "lmcache_document": {}},
        {"lmcache_document": {"document_id": "A", "start": 4, "end": 5}},
        {
            "lmcache_documents": [
                {"document_id": "A", "start": 0, "end": 3},
                {"document_id": "B", "start": 2, "end": 4},
            ]
        },
        {
            "lmcache_documents": [
                {"document_id": "A", "start": 0, "end": 2},
                {"document_id": "A", "start": 0, "end": 2},
            ]
        },
    ],
)
def test_invalid_document_span_lists(params):
    with pytest.raises(ValueError):
        parse_document_spans(params, 5)
