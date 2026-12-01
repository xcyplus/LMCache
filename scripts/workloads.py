"""Freeze Phase 10A tokenized inputs on a local Mistral tokenizer."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random


SEED = 312
MAX_CONTEXT = 16384
MAX_OUTPUT = 128
HEADER = (
    '[INST] Answer the question from the reference documents. '
    'Give only the short answer.\nReferences:\n'
)
QUERY_LABEL = '\nQuestion: '
ANSWER_INSTRUCTION = '\nAnswer only with the answer. [/INST]'
REFERENCE_LABELS = tuple(f'\nReference {slot}:\n' for slot in (1, 2, 3))


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def assemble(tokenizer, documents, question, *, row_id, trace_id,
             gold=None, evidence=None, **metadata):
    header = tokenizer.encode(HEADER, add_special_tokens=True)
    prompt = list(header)
    spans = []
    for label, (document_id, ids) in zip(REFERENCE_LABELS, documents, strict=True):
        assert ids, document_id
        prompt.extend(encode(tokenizer, label))
        start = len(prompt)
        prompt.extend(ids)
        spans.append({'document_id': document_id, 'version': '1',
                      'start': start, 'end': len(prompt)})
    suffix = encode(tokenizer, QUERY_LABEL + question + ANSWER_INSTRUCTION)
    prompt.extend(suffix)
    assert len(prompt) + MAX_OUTPUT <= MAX_CONTEXT, row_id
    assert prompt[spans[-1]['end']:] == suffix, row_id
    return dict(id=row_id, trace_id=trace_id, seed=SEED, question=question,
                gold=gold if gold is not None else '', has_gold=gold is not None,
                prompt=prompt, spans=spans, evidence=evidence or [],
                prompt_hash=sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest(),
                doc_tokens=sum(span['end'] - span['start'] for span in spans),
                nondoc_tokens=len(prompt)-sum(span['end'] - span['start'] for span in spans),
                **metadata)


def quality_case(tokenizer, row, index):
    """Keep retrieval order and group adjacent paragraphs into three KV spans."""
    row_id = row['_id']
    context = row['context']
    if len(context) < 3:
        raise ValueError(f'{row_id} contains fewer than three retrieved paragraphs')
    chunks = [[], [], []]
    local_facts = []
    labeled = {tuple(fact) for fact in row['supporting_facts']}
    for position, (title, sentences) in enumerate(context):
        slot = position * len(chunks) // len(context)
        tokens = chunks[slot]
        tokens.extend(encode(tokenizer, f'\n{title}\n'))
        for sentence_index, sentence in enumerate(sentences):
            ids = encode(tokenizer, ' ' + sentence)
            if (title, sentence_index) in labeled:
                local_facts.append((title, sentence_index, sentence, slot, len(tokens), ids))
            tokens.extend(ids)

    suffix = encode(tokenizer, QUERY_LABEL + row['question'] + ANSWER_INSTRUCTION)
    overhead = len(tokenizer.encode(HEADER, add_special_tokens=True)) + len(suffix)
    overhead += sum(len(encode(tokenizer, label)) for label in REFERENCE_LABELS)
    # Truncate only for the context limit, without selecting paragraphs using labels.
    capacity = MAX_CONTEXT - MAX_OUTPUT - overhead
    if capacity < len(chunks):
        raise ValueError(f'{row_id} question exceeds the context budget')
    initial_lengths = list(map(len, chunks))
    if sum(initial_lengths) > capacity:
        for slot, tokens in enumerate(chunks):
            room = capacity - (len(chunks) - slot - 1)
            chunks[slot] = tokens[:room]
            capacity -= len(chunks[slot])

    result = assemble(
        tokenizer, [(f'q1:{row_id}:{slot}', ids) for slot, ids in enumerate(chunks)],
        row['question'], gold=row['answer'], row_id=row_id, trace_id=f'Q1:{index:03}',
        workload='hotpotqa_distractor_retrieval_order', supporting_facts=row['supporting_facts'],
        question_type=row.get('type'), level=row.get('level'), source_titles=[title for title, _ in context],
        original_doc_lengths=initial_lengths, actual_doc_lengths=list(map(len, chunks)),
    )
    mapped = set()
    for title, sentence_index, sentence, slot, offset, ids in local_facts:
        span = result['spans'][slot]
        start = span['start'] + offset
        retained = max(0, min(len(ids), span['end'] - start))
        end = start + retained
        if retained:
            assert result['prompt'][start:end] == ids[:retained], (row_id, title, sentence_index)
        result['evidence'].append(dict(title=title, sentence_index=sentence_index,
                                       sentence=sentence, document=slot, original_count=len(ids),
                                       retained_count=retained, start=start if retained else None,
                                       end=end if retained else None))
        mapped.add((title, sentence_index))
    for title, index in sorted(labeled - mapped):
        result['evidence'].append(dict(title=title, sentence_index=index, sentence=None,
                                       document=None, original_count=None, retained_count=0,
                                       start=None, end=None))
    return result


def synthetic_documents(tokenizer):
    """Produce a shared text bank whose token prefixes define the length scan."""
    topics = ('river restoration', 'urban orchards', 'water quality',
              'wetland surveys', 'park access', 'soil monitoring')
    actions = ('recorded daily observations', 'published a progress summary',
               'calibrated the measuring equipment', 'rechecked the previous records')
    docs = []
    for index, topic in enumerate(topics):
        lines = [
            f'In section {section}, the {topic} team {actions[(section + index) % len(actions)]}. '
            f'The entry describes the location, date and reason for survey {section + 100}.\n'
            for section in range(256)
        ]
        tokens = encode(tokenizer, f'{topic.title()} field report.\n' + ''.join(lines))
        assert len(tokens) >= 4096
        docs.append(tokens)
    return docs


def labeled_document(bank, index, size):
    return f'synthetic:{size}:{index}', bank[index][:size]


def query_bank(tokenizer, count):
    # Single letters keep the non-document lengths constant within each trace.
    candidates = [
        f'What procedure is described in the reports for survey group {letter}?'
        for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    ]
    by_length = {}
    for question in candidates:
        suffix = encode(tokenizer, QUERY_LABEL + question + ANSWER_INSTRUCTION)
        by_length.setdefault(len(suffix), []).append(question)
    largest = max(by_length.values(), key=len)
    if len(largest) < count:
        raise ValueError(f'Expected {count} unique queries of the same length')
    return largest[:count]


def length_cases(tokenizer, bank, queries, size):
    documents = [labeled_document(bank, index, size) for index in range(3)]
    return [
        assemble(tokenizer, documents, question, row_id=f'a1:{size}:{index:03}',
                 trace_id=f'A1:{size}:{index:03}', workload='synthetic_length_scan',
                 nominal_doc_tokens=size, smoke=index < 3)
        for index, question in enumerate(queries)
    ]


def position_cases(tokenizer, bank, queries):
    size = 512
    base = (0, 1, 2)
    alternatives = [order for order in permutations(base) if order[0] != base[0]][:3]
    alternatives.extend(((3, 1, 2), (4, 0, 2)))

    def case(scenario, index, order, question, detail):
        return assemble(tokenizer, [labeled_document(bank, i, size) for i in order],
                        question, row_id=f'a7:{scenario}:{index:03}', trace_id=f'A7:{scenario}:{index:03}',
                        workload='synthetic_position_reuse', scenario=scenario,
                        scenario_detail=detail, nominal_doc_tokens=size)

    warm = [
        case('warm', 0, base, queries[0], 'reference_order'),
        case('warm', 1, (5, 3, 4), queries[1], 'replacement_document_bank'),
    ]
    scenarios = [
        *[case('identical_prompt', i, base, queries[0], 'identical_prompt') for i in range(5)],
        *[case('same_docs_new_query', i, base, queries[i+2], 'changed_query') for i in range(5)],
        *[case('reordered_or_replaced', i, order, queries[i+7], 'reordered' if i < 3 else 'replaced')
          for i, order in enumerate(alternatives)],
    ]
    assert len({row['nondoc_tokens'] for row in warm + scenarios}) == 1
    assert len({len(row['prompt']) for row in warm + scenarios}) == 1
    assert {span['document_id'] for row in scenarios for span in row['spans']} <= {
        span['document_id'] for row in warm for span in row['spans']
    }
    return warm, scenarios


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def historical_ids(records):
    return {str(row.get('sample_id') or row.get('_id') or row['id']) for row in records}


def write_json(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('hotpot', 'historical', 'development', 'model', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    raw = read_json(args.hotpot)
    historical = historical_ids(read_json(args.historical))
    development = historical_ids(read_json(args.development))
    exclusion = historical | development
    if len(historical) != 200 or len(development) != 35:
        raise ValueError(f'Expected 200 historical IDs and 35 development IDs, got {len(historical)}/{len(development)}')
    if len({row['_id'] for row in raw}) != len(raw):
        raise ValueError('HotpotQA validation data contains duplicate sample IDs')
    if not exclusion <= {row['_id'] for row in raw}:
        raise ValueError('Historical and development IDs must belong to the supplied validation split')
    selected = random.Random(SEED).sample([row for row in raw if row['_id'] not in exclusion], 150)
    assert not {row['_id'] for row in selected} & exclusion
    cases = [quality_case(tokenizer, row, index) for index, row in enumerate(selected)]
    bank = synthetic_documents(tokenizer)
    queries = query_bank(tokenizer, 23)
    warm, position = position_cases(tokenizer, bank, queries)
    outputs = {'q1.json': cases, 'a7.json': position, 'a7_warm.json': warm}
    outputs.update({f'a1_{size}.json': length_cases(tokenizer, bank, queries, size)
                    for size in (512, 2048, 4096)})
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in outputs.items():
        write_json(args.output / name, records)
    provenance = dict(seed=SEED, hotpot=str(args.hotpot), historical=str(args.historical),
                      development=str(args.development), model=str(args.model),
                      tokenizer_class=type(tokenizer).__name__, historical_ids=len(historical),
                      development_ids=len(development), excluded_ids=len(exclusion),
                      q1_ids=[row['id'] for row in cases],
                      q1_rows_with_truncated_context=sum(row['original_doc_lengths'] != row['actual_doc_lengths']
                                                         for row in cases),
                      q1_rows_with_unmapped_or_truncated_evidence=sum(
                          any(f['original_count'] is None or f['retained_count'] != f['original_count']
                              for f in row['evidence']) for row in cases),
                      data_source_sha256={name: sha256(path.read_bytes()).hexdigest() for name, path in (
                          ('hotpot', args.hotpot), ('historical', args.historical),
                          ('development', args.development))},
                      manifest_sha256={name: sha256((args.output / name).read_bytes()).hexdigest() for name in outputs},
                      counts={name: len(rows) for name, rows in outputs.items()},
                      q1_document_layout='three contiguous groups of supplied distractor-validation paragraphs',
                      a4_manifest='a1_4096.json')
    write_json(args.output / 'workload_manifest.json', provenance)
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == '__main__':
    main()
