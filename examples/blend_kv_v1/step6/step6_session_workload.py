# SPDX-License-Identifier: Apache-2.0
"""Construct controlled HotpotQA repetition traces with one prewarmed request."""

from functools import lru_cache
import json
from pathlib import Path
import random

from step6_workload import build_cases


@lru_cache(maxsize=1)
def dataset(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_workload(tokenizer, data_path, size, rate, seed):
    distinct = round(size * (1 - rate / 100)) + 1
    if not 1 <= distinct <= size:
        raise ValueError("The trace cannot fit the requested miss count")
    cases = build_cases(dataset(data_path), tokenizer, [4096], distinct, seed)
    order = list(range(1, distinct))
    order.extend(i % distinct for i in range(size - distinct))
    random.Random(seed + rate).shuffle(order)
    layout, workload = [], []
    separator = tokenizer.encode(" # # ", add_special_tokens=False)
    for index, case_index in enumerate([0, *order]):
        case = cases[case_index]
        original = case["prompt"]
        docs = [span["document_id"] for span in case["spans"]]
        spans, tokens = [], []
        cursor = 0
        for span in case["spans"]:
            tokens.extend(original[cursor:span["start"]])
            tokens.extend(separator)
            start = len(tokens)
            tokens.extend(original[span["start"]:span["end"]])
            spans.append(dict(document_id=span["document_id"], start=start, end=len(tokens)))
            cursor = span["end"]
        tokens.extend(separator)
        tokens.extend(original[cursor:])
        layout.append(docs)
        workload.append(dict(index=index, question_id=case["id"], documents=docs,
                             spans=spans, tokens=tokens, gold=case["gold"]))
    return layout, workload
