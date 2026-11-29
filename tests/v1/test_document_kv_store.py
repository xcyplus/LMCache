# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

from lmcache.v1.document_kv import DocumentKVStore, DocumentSpan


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
    assert store.load(key, 2) is None
    store.save(key, 2, layers)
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
        {"document_id": "A", "start": 4, "end": 5},
    ],
)
def test_invalid_document_span(metadata):
    with pytest.raises(ValueError):
        DocumentSpan.from_metadata(metadata, 5)
