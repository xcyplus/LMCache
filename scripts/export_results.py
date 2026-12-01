"""Flatten Phase 11 raw observations into the requested CSV."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def main(raw, run_id, output):
    rows = []
    for size in (512, 1024, 4096):
        for row in read_rows(raw/f'probe_{size}'/'rows.jsonl'):
            row.pop('per_layer')
            logits = row.pop('logits')
            row.update(strategy='prefill_probe', probe_source_tokens=size,
                       logit_max_relative_rms=logits['relative_rms'] if logits else None,
                       logit_max_abs=logits['max_abs'] if logits else None)
            rows.append(row)
    for row in read_rows(raw/run_id/'rows.jsonl'):
        row.pop('per_layer', None)
        if 'output_tokens' in row:
            row['output_tokens'] = json.dumps(row['output_tokens'])
        rows.append(row)
    fields = ('case_id strategy doc_id version_id repeat token_count prefix_tokens recompute_tokens '
              'ssd_read_bytes ssd_write_bytes physical_cache_bytes logical_cache_bytes build_ms gpu_ms '
              'ttft_ms engine_ttft_ms foreground_wait_ms cache_state status').split()
    fields.extend(sorted(set().union(*(row.keys() for row in rows)) - set(fields)))
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    probes = [r for r in rows if r.get('strategy')=='prefill_probe']
    measured_logits = [r for r in probes if r['logit_max_relative_rms'] is not None]
    legacy = [json.loads((raw/f'probe_{size}'/'static_compare.json').read_text())
              for size in (512,1024,4096)]
    print('probe', len(probes), max(r['kv_max_relative_rms'] for r in probes),
          max(r['logit_max_relative_rms'] for r in measured_logits),
          sum(r['first_token_equal'] is True for r in measured_logits),
          len(measured_logits), 'legacy', max(l[k]['relative_rms'] for depth in legacy for l in depth for k in ('k','v')))
    groups = defaultdict(list)
    for row in rows:
        if 'edit_token' in row:
            groups[row['case_id'], row['strategy']].append(row)
    for key, data in groups.items():
        print(*key, len(data), *(round(median(row[k] for row in data),2)
              for k in ('build_ms','gpu_ms','ssd_read_bytes','ssd_write_bytes')),
              'read ms', round(median(row['disk_read_ms'] or 0 for row in data),2),
              'commit ms', round(median(row['commit_ms'] for row in data),2))
    for row in rows:
        if row['case_id'] in ('T01_space','T07_wait','T05_pending','T06_first_hit','T10_static','T09_quota'):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    main(args.raw, args.run_id, args.output)
