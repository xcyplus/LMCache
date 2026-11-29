# SPDX-License-Identifier: Apache-2.0
"""Build paired HotpotQA length sweeps for the DocCache experiments."""

import random


def build_cases(raw, tokenizer, lengths, count, seed):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    rng = random.Random(seed)
    candidates = list(raw)
    rng.shuffle(candidates)
    header = tokenizer.encode(
        "[INST] Answer the question from the reference documents. "
        "Give only the short answer.\nReferences:\n",
        add_special_tokens=True,
    )
    cases = []
    for row in candidates:
        support = {}
        for title, index in row["supporting_facts"]:
            support.setdefault(title, set()).add(index)
        context = dict(row["context"])
        if row["type"] != "bridge" or len(support) != 2 or not support.keys() <= context.keys():
            continue
        evidence = []
        for title, indices in support.items():
            sentences = context[title]
            if not indices or max(indices) >= len(sentences):
                break
            ids = encode(f"\n{title}\n")
            offsets = []
            for index, sentence in enumerate(sentences):
                if index in indices:
                    start = len(ids)
                    ids.extend(encode(" " + sentence))
                    offsets.append((start, len(ids)))
            evidence.append((ids, offsets))
        if len(evidence) != 2 or any(len(ids) > 256 for ids, _ in evidence):
            continue
        distractors = [
            encode(f"\n{title}\n" + " ".join(sentences) + "\n")
            for title, sentences in row["context"] if title not in support and sentences
        ]
        if not distractors:
            continue
        evidence.append(([], []))
        suffix = encode(f"\nQuestion: {row['question']}\nAnswer only with the answer. [/INST]")
        for length in lengths:
            prompt = header.copy()
            spans, evidence_spans = [], []
            for i, (ids, offsets) in enumerate(evidence):
                prompt.extend(encode(f"\nReference {i + 1}:\n"))
                start = len(prompt)
                filler = [token for part in (distractors[i:] + distractors[:i]) for token in part]
                need = length - len(ids)
                padding = (filler * (1 + need // len(filler)))[:need]
                split = need * (i + 1) // 4
                prompt.extend(padding[:split] + ids + padding[split:])
                key = f"step6:{row['_id']}:{length}:{i}"
                spans.append({"document_id": key, "start": start, "end": len(prompt)})
                evidence_spans.extend((start + split + lo, start + split + hi) for lo, hi in offsets)
            prompt.extend(suffix)
            cases.append({
                "id": f"{row['_id']}:{length}", "group": str(length),
                "gold": row["answer"], "question": row["question"],
                "support_ids": [span["document_id"] for span in spans[:2]],
                "evidence_spans": evidence_spans, "spans": spans, "prompt": prompt,
            })
        if len(cases) == count * len(lengths):
            break
    if len(cases) != count * len(lengths):
        raise ValueError(f"Found only {len(cases) // len(lengths)} eligible HotpotQA questions")
    return cases
