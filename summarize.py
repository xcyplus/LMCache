"""Report Phase 9 paired quality, latency, and score fidelity."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read(stage):
    path = Path(stage) / 'rows.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()] if path.is_file() else []


def grouped(rows):
    out = defaultdict(dict)
    for row in rows:
        keys = out[row['variant']]
        assert row['question_id'] not in keys
        keys[row['question_id']] = row
    return out


def gate(stage='pilot', reference='baseline', variants=('no_commit', 'reuse')):
    groups = grouped(read(stage))
    assert {name: len(rows) for name, rows in groups.items()} == dict.fromkeys((reference, *variants), 5)
    for mode in variants:
        for q, row in groups[mode].items():
            base = groups[reference][q]
            for key in ('selected', 'selected_scores', 'scores', 'output_tokens'):
                assert row[key] == base[key], (q, mode, key)
            assert row['logits_max_abs'] == max(row['layer_sample_max_abs'].values()) == 0, (q, mode)
    print('Pilot passed: ordered Top-K, scores, output tokens, sampled layer KV/attention and first logits match exactly.')


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(experiment, rows, baseline):
    groups = grouped(rows)
    if baseline not in groups:
        return []
    summary = []
    for mode, data in groups.items():
        keys = sorted(data.keys() & groups[baseline].keys())
        if not keys:
            continue
        records = list(data.values())
        pairs = [(groups[baseline][key], data[key]) for key in keys]
        rng = np.random.default_rng(312)
        selections = rng.integers(0, len(pairs), (10000, len(pairs)))
        out = dict(stage=experiment, variant=mode, reference=baseline, valid=len(records), paired=len(pairs))
        for field in ('ttft_ms','pass1_ms','pass2_ms','peak_allocated_bytes','peak_reserved_bytes',
                      'retained_bytes','temporary_peak_bytes','pinned_bytes','pinned_cache_fill_ms'):
            values = [r[field] for r in records if r.get(field) is not None]
            if values:
                p50, p95 = np.percentile(values, [50,95])
                out.update({field+'_p50': float(p50), field+'_p95': float(p95)})
        for field in ('em','f1','evidence_recall','evidence_precision','ttft_ms'):
            factor = 1 if field == 'ttft_ms' else 100
            deltas = np.array([(b[field]-a[field])*factor for a,b in pairs])
            out[field+'_mean'] = factor*float(np.mean([r[field] for r in records]))
            ci = np.percentile(deltas[selections].mean(axis=1), [2.5,97.5])
            out.update({field+'_delta': float(deltas.mean()), field+'_lo': float(ci[0]), field+'_hi': float(ci[1])})
        out['micro_evidence_recall_pct'] = 100*sum(r['covered'] for r in records)/sum(r['evidence_count'] for r in records)
        out['topk_overlap'] = float(np.mean([len(set(a['selected']) & set(b['selected']))/len(a['selected']) for a,b in pairs]))
        rank_correlations = []
        for a,b in pairs:
            x = {token:i for i,token in enumerate(a['selected'])}
            y = {token:i for i,token in enumerate(b['selected'])}
            common = sorted(x.keys() & y.keys())
            if len(common) > 1:
                xr = np.argsort(np.argsort([x[token] for token in common]))
                yr = np.argsort(np.argsort([y[token] for token in common]))
                rank_correlations.append(float(np.corrcoef(xr,yr)[0,1]))
        out['common_topk_rank_spearman_mean'] = float(np.mean(rank_correlations)) if rank_correlations else None
        out['ordered_topk_equal'] = sum(a['selected']==b['selected'] for a,b in pairs)
        out['score_vector_equal'] = sum(a['scores']==b['scores'] for a,b in pairs)
        out['output_equal'] = sum(a['output_tokens']==b['output_tokens'] for a,b in pairs)
        out['f1_worse'] = sum(a['f1']>b['f1'] for a,b in pairs)
        out['f1_better'] = sum(a['f1']<b['f1'] for a,b in pairs)
        summary.append(out)
    return summary


def main():
    stages = {stage: read(stage) for stage in ('pilot','p0','profile','p2','p3','profile_packed','hot_pin')}
    write('summary.csv', compare('p0', stages['p0'], 'baseline') + compare('p2', stages['p2'], 'reuse')
          + compare('p3', stages['p3'], 'reuse') + compare('hot_pin', stages['hot_pin'], 'baseline'))
    profile = []
    for stage in ('profile', 'profile_packed'):
        for mode, records in grouped(stages[stage]).items():
            rows = list(records.values())
            for metric in sorted(set().union(*(r['breakdown'].keys() for r in rows))):
                values = [r['breakdown'].get(metric, 0) for r in rows]
                profile.append(dict(stage=stage, variant=mode, metric=metric, count=len(values), median=float(np.median(values))))
            profile.append(dict(stage=stage, variant=mode, metric='h2d_bytes', count=len(rows),
                                median=float(np.median([r['h2d_bytes'] for r in rows]))))
    write('profile.csv', profile)


if __name__ == '__main__':
    if '--gate' in sys.argv:
        gate()
    elif '--gate-packed' in sys.argv:
        gate('pilot_packed', 'reuse', ('packed', 'packed_async'))
    elif '--gate-hot-pin' in sys.argv:
        gate('pilot_hot_pin', 'reuse', ('pinned_cache',))
    else:
        main()
