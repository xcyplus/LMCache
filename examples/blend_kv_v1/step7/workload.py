"""Freeze the random sample and map evidence through exact token assembly."""

import random


def assemble(row, tokenizer, length, background, seed):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    facts = {tuple(fact) for fact in row['supporting_facts']}
    titles = {title for title, _ in facts}
    slots = [([], []), ([], []), ([], [])]
    next_support = 0
    next_other = 0
    for title, sentences in row['context']:
        if title in titles:
            ids, mapped = slots[next_support % 3]
            next_support += 1
        else:
            ids, mapped = slots[next_other % 3]
            next_other += 1
        ids.extend(encode(f'\n{title}\n'))
        for index, sentence in enumerate(sentences):
            pieces = encode(' ' + sentence)
            if (title, index) in facts:
                mapped.append((title, index, sentence, len(ids), pieces))
            ids.extend(pieces)

    prompt = tokenizer.encode(
        '[INST] Answer the question from the reference documents. '
        'Give only the short answer.\nReferences:\n', add_special_tokens=True,
    )
    spans = []
    evidence = []
    rng = random.Random(f"{seed}:{row['_id']}")
    cursor = rng.randrange(len(background))
    for slot, (ids, mapped) in enumerate(slots):
        prompt.extend(encode(f'\nReference {slot + 1}:\n'))
        start = len(prompt)
        available = max(0, length - len(ids))
        padding = []
        while len(padding) < available:
            title, sentences = background[cursor % len(background)]
            cursor += 1
            if title not in {title for title, _ in row['context']}:
                padding.extend(encode(f'\n{title}\n' + ' '.join(sentences) + '\n'))
        padding = padding[:available]
        insert = rng.randrange(available + 1)
        prompt.extend((padding[:insert] + ids + padding[insert:])[:length])
        spans.append({'start': start, 'end': len(prompt),
                      'document_id': f"p0:{row['_id']}:{length}:{slot}"})
        for title, index, sentence, offset, pieces in mapped:
            lo = start + insert + offset
            hi = min(lo + len(pieces), len(prompt))
            retained = max(0, hi - lo)
            if retained:
                assert prompt[lo:hi] == pieces[:retained]
            evidence.append(dict(title=title, sentence_index=index, sentence=sentence,
                                 document=slot, original_count=len(pieces),
                                 start=lo if retained else None, end=hi if retained else None,
                                 retained_count=retained))
    mapped_facts = {(fact['title'], fact['sentence_index']) for fact in evidence}
    for title, index in sorted(facts - mapped_facts):
        evidence.append(dict(title=title, sentence_index=index, sentence=None, document=None,
                             original_count=None, start=None, end=None, retained_count=0))
    prompt.extend(encode(f"\nQuestion: {row['question']}\nAnswer only with the answer. [/INST]"))
    assert all(span['end'] - span['start'] == length for span in spans)
    return dict(id=row['_id'], gold=row['answer'], question=row['question'],
                question_type=row['type'], level=row.get('level'), supporting_facts=row['supporting_facts'],
                context=row['context'], spans=spans, prompt=prompt, evidence=evidence)


def workloads(raw, tokenizer, length, count, seed):
    selected = random.Random(seed).sample(raw, count)
    ids = {row['_id'] for row in selected}
    assert len(ids) == count
    background = [(title, sentences) for row in raw if row['_id'] not in ids
                  for title, sentences in row['context'] if sentences]
    return [assemble(row, tokenizer, length, background, seed) for row in selected]


def validate_mapping():
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return ([0] if add_special_tokens else []) + list(text.encode())

    row = dict(_id='mapping', question='Q?', answer='A', type='bridge',
               context=[('A', ['same', 'same', 'other']), ('B', ['support']), ('C', ['distract'])],
               supporting_facts=[('A', 1), ('B', 0), ('absent', 0)])
    background = [('F', ['padding ' * 20])]
    wide = assemble(row, Tokenizer(), 40, background, 7)
    first, second, absent = wide['evidence']
    assert wide['prompt'][first['start'] - 5:first['start']] == list(b' same')
    assert wide['prompt'][first['start']:first['end']] == list(b' same')
    assert wide['prompt'][second['start']:second['end']] == list(b' support')
    assert absent['start'] is None
    narrow = assemble(row, Tokenizer(), 10, background, 7)
    assert [fact['retained_count'] for fact in narrow['evidence']] == [2, 7, 0]
