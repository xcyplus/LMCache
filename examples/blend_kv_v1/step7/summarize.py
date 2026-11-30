"""Export raw rows, paired confidence intervals, and evidence plots."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np


def read_lines(path):
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    return []


def write_csv(path, rows, fields=None):
    columns = list(fields or dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False)
                             if isinstance(row[key], (dict, list)) else row[key]
                             for key in columns if key in row})


def percentile(rows, key, p=50):
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(np.percentile(values, p)) if values else None


def coverage(rows):
    total = sum(row['evidence_tokens'] for row in rows)
    return 100 * sum(row['covered_evidence'] for row in rows) / total if total else None


def strata(row):
    facts = row['facts']
    present = [fact for fact in facts if fact['retained_count']]
    yield 'overall', 'all'
    yield 'question_type', row['question_type']
    yield 'evidence_completeness', 'partial_or_missing' if any(
        fact['retained_count'] != fact['original_count'] or not fact['retained_count'] for fact in facts
    ) else 'complete'
    if present:
        quantiles = []
        for fact in present:
            span = row['D'][fact['document']]
            quantiles.append((fact['start'] - span['start']) / (span['end'] - span['start']))
        yield 'median_evidence_position', str(min(3, int(4 * np.median(quantiles))) + 1)
    yield 'evidence_tokens', '<=64' if row['evidence_tokens'] <= 64 else '>64'
    prompt_length = row['document_tokens'] + len(row['forced']) + int(row['strategy'] != 'full')
    yield 'prompt_tokens', '<=12360' if prompt_length <= 12360 else '>12360'


def quality_summary(quality, cases):
    successful = [row for row in quality if row.get('status') == 'ok']
    baseline = {row['question_id']: row for row in successful if row['strategy'] == 'full'}
    attempted = defaultdict(lambda: defaultdict(list))
    expected = defaultdict(set)
    for row in quality:
        if 'strategy' in row:
            attempted[row['strategy'], row['ratio']]['overall', 'all'].append(row)
    for row in successful:
        for stratum in list(strata(row))[1:]:
            attempted[row['strategy'], row['ratio']][stratum].append(row)
            expected[stratum].add(row['question_id'])
    out = []
    for (mode, ratio), groups in sorted(attempted.items()):
        for (group, label), trials in groups.items():
            ok = [row for row in trials if row['status'] == 'ok']
            pairs = [(baseline[row['question_id']], row) for row in ok if row['question_id'] in baseline]
            target = len(cases) if group == 'overall' else len(expected[group, label])
            info = dict(domain='quality', strategy=mode, ratio=ratio, stratum=group, label=label,
                        target=target, valid=len(ok), paired=len(pairs), failed_or_missing=max(0, target-len(ok)),
                        ttft_p50_ms=percentile(ok, 'ttft_ms'), ttft_p95_ms=percentile(ok, 'ttft_ms', 95),
                        e2e_p50_ms=percentile(ok, 'e2e_ms'), micro_evidence_recall_pct=coverage(ok),
                        em_pct=100 * float(np.mean([row['em'] for row in ok])) if ok else None,
                        f1_pct=100 * float(np.mean([row['f1'] for row in ok])) if ok else None)
            if pairs:
                n = len(pairs)
                rng = np.random.default_rng(312)
                resampled = rng.integers(0, n, size=(10000, n))
                for metric in ('em', 'f1'):
                    delta = np.array([100 * (test[metric] - full[metric]) for full, test in pairs])
                    lo, hi = np.percentile(delta[resampled].mean(axis=1), [2.5, 97.5])
                    info.update({f'{metric}_delta_pp': float(delta.mean()), f'{metric}_lo_pp': float(lo),
                                 f'{metric}_hi_pp': float(hi)})
                info.update(full_correct_test_wrong=sum(a['em'] == 1 and b['em'] == 0 for a, b in pairs),
                            full_wrong_test_correct=sum(a['em'] == 0 and b['em'] == 1 for a, b in pairs),
                            identical_outputs=sum(a['token_ids'] == b['token_ids'] for a, b in pairs),
                            f1_worse=sum(a['f1'] > b['f1'] for a, b in pairs),
                            f1_better=sum(a['f1'] < b['f1'] for a, b in pairs))
                info['passes_tentative_gate'] = n >= 200 and min(info['em_lo_pp'], info['f1_lo_pp']) >= -2
            out.append(info)
    return out


def io_summary(trials):
    groups = defaultdict(list)
    for row in trials:
        groups[row['document_tokens_each'], row['scenario']].append(row)
    out = []
    for (length, mode), rows in sorted(groups.items()):
        target = 20 if length == 4096 else 10
        formal = [row for row in rows if not row.get('profile')]
        ok = [row for row in formal if row['status'] == 'ok']
        baseline = [row for row in groups[length, 'IO-D'] if not row.get('profile') and row['status'] == 'ok']
        p50 = percentile(ok, 'ttft_ms')
        base = percentile(baseline, 'ttft_ms')
        profiles = [row for row in rows if row.get('profile') and row['status'] == 'ok']
        profile = profiles[0] if profiles else {}
        out.append(dict(domain='io', strategy=mode, document_tokens_each=length, target=target,
                        attempted=len(formal), valid=len(ok), failed_or_missing=target-len(ok),
                        failed_or_invalid_attempts=len(formal)-len(ok),
                        ttft_p50_ms=p50, ttft_p95_ms=percentile(ok, 'ttft_ms', 95),
                        e2e_p50_ms=percentile(ok, 'e2e_ms'), speedup=base / p50 if base and p50 else None,
                        process_read_bytes_p50=percentile(ok, 'process_read_bytes'),
                        nvme_read_bytes_p50=percentile(ok, 'nvme_read_bytes'),
                        peak_allocated_bytes_p50=percentile(ok, 'peak_allocated_bytes'),
                        peak_reserved_bytes_p50=percentile(ok, 'peak_reserved_bytes'),
                        direct_read_p50_ms=percentile([{'ms': sum(r['direct_read_ms'] for r in row['direct'])}
                                                       for row in ok if row.get('direct')], 'ms'),
                        device_read_latency_p50_ms=percentile(ok, 'device_read_latency_ms'),
                        h2d_bytes=profile.get('h2d_bytes'), h2d_host_ms=profile.get('h2d_host_ms'),
                        gpu_event_ms=profile.get('cuda_event_ms')))
    return out


def plots(evidence, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import SymLogNorm

    ratios = (15, 30, 50, 100)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout='constrained')
    fig2, map_axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, layout='constrained')
    for ax, map_ax, ratio in zip(axes.flat, map_axes.flat, ratios, strict=True):
        selected = [row for row in evidence if row['strategy'] == 'blend' and row['ratio'] == ratio]
        paired = [row for row in selected if row['evidence_recall'] is not None]
        ax.scatter([100 * row['evidence_recall'] for row in paired], [100 * row['f1'] for row in paired], alpha=.25)
        ax.set(title=f'{ratio}% recompute (n={len(paired)})', xlabel='Evidence recall (%)', ylabel='Answer F1 (%)')
        counts = np.zeros((6, 64))
        for row in selected:
            for source, offset in (('S', 0), ('E', 3)):
                values = np.asarray(row[source], dtype=int)
                for slot, span in enumerate(row['D']):
                    lo, hi = span['start'], span['end']
                    relative = values[(values >= lo) & (values < hi)] - lo
                    counts[offset + slot] += np.bincount(relative * 64 // (hi - lo), minlength=64)
        rates = 100 * counts[:3] / max(1, 64 * len(selected))
        ev_rates = 100 * counts[3:] / max(1, 64 * len(selected))
        image = map_ax.imshow(np.vstack((rates, ev_rates)), aspect='auto',
                              norm=SymLogNorm(linthresh=.1, vmin=0, vmax=100),
                              cmap='magma', extent=(0, 100, 6, 0))
        map_ax.set(title=f'{ratio}% recompute (n={len(selected)})', xlabel='Relative document position (%)',
                   yticks=np.arange(6) + .5, yticklabels=['S1', 'S2', 'S3', 'E1', 'E2', 'E3'])
    fig.savefig(path / 'evidence_f1.png', dpi=150)
    fig2.colorbar(image, ax=map_axes, label='Token frequency (%)')
    fig2.savefig(path / 'evidence_heatmap.png', dpi=150)


def main(root):
    quality = read_lines(root / 'quality' / 'rows.jsonl')
    dataset = root / 'quality' / 'workloads.json'
    cases = json.loads(dataset.read_text(encoding='utf8')) if dataset.is_file() else []
    trials = read_lines(root / 'io' / 'rows.jsonl')
    for row in trials:
        if "device_io" in row:
            row["nvme_read_bytes"] = sum(row["device_io"][name][1] for name in ("nvme1n1", "nvme2n1"))
    evidence = [row for row in quality if row.get('status') == 'ok']
    for row in evidence:
        row['hit_rate'] = row['hits'] / row['total_docs'] if row['total_docs'] else None
        row['native_final_prompt_tokens'] = int(row['strategy'] != 'full')
    write_csv(root / 'quality_raw.csv', [{key: val for key, val in row.items()
                                         if key not in {'E', 'S', 'D', 'forced', 'facts'}} for row in quality])
    write_csv(root / 'evidence_raw.csv', evidence, ['question_id', 'question_type', 'strategy', 'ratio', 'f1', 'em',
              'E', 'S', 'D', 'forced', 'facts', 'evidence_tokens', 'covered_evidence', 'evidence_recall', 'evidence_precision'])
    write_csv(root / 'io_raw.csv', [{key: val for key, val in row.items()
                                    if key not in {'E', 'S', 'D', 'forced', 'facts'}} for row in trials])
    write_csv(root / 'summary.csv', quality_summary(quality, cases) + io_summary(trials))
    if evidence:
        plots(evidence, root)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
