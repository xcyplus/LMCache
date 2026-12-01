"""Summarize the Phase 10A trace without replacing or recoding its raw observations."""

import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
import random
import re
from statistics import mean


SCHEMA = '''experiment_id run_id method commit_id request_id sample_id trace_id seed document_ids versions
prompt_hash doc_tokens nondoc_tokens output_tokens target_hit_ratio prefix_hit_tokens doc_hit_tokens
pinned_hit_tokens page_hit_tokens physical_ssd_tokens miss_tokens target_recompute_ratio
selected_recompute_tokens actual_recompute_tokens token_layer_work configured_concurrency active_requests
arrival_ts first_token_ts finish_ts queue_ms ttft_ms prefill_ms e2e_ms pass1_ms pass2_ms score_ms topk_ms
kv_read_ms h2d_ms h2d_bytes rope_ms build_ms pinned_fill_ms ssd_read_bytes ssd_write_bytes
peak_gpu_allocated_bytes peak_gpu_reserved_bytes peak_host_rss_bytes pinned_bytes status error_reason
prediction ground_truth em f1'''.split()
ALIASES = {
    'sample_id': ('question_id', 'id'), 'ground_truth': ('gold', 'gold_answer'),
    'prediction': ('predictions', 'answer'), 'prefix_hit_tokens': ('prefix_cached_tokens',),
    'doc_hit_tokens': ('document_hit_tokens',), 'prefill_ms': ('prefill_wall_ms',),
    'peak_gpu_allocated_bytes': ('peak_allocated_bytes',),
    'peak_gpu_reserved_bytes': ('peak_reserved_bytes',), 'pinned_fill_ms': ('pinned_cache_fill_ms',),
    'actual_recompute_tokens': ('recomputed_tokens',), 'document_ids': ('doc_ids',),
    'status': ('state',), 'error_reason': ('error', 'reason'),
}
METHODS = {'full': 'M0', 'no_cache': 'M0', 'lmcache': 'M1', 'cacheblend': 'M2', 'baseline': 'M3',
           'prophet': 'M4', 'reuse': 'M4', 'pinned_cache': 'M5', 'pinned': 'M5', 'mmap': 'M4',
           'm4-ssd': 'M4'}
MEDIA = {'hot': 'page_cache', 'page': 'page_cache', 'page_hot': 'page_cache', 'warm': 'page_cache',
         'cold': 'physical_ssd', 'cold_mmap': 'physical_ssd', 'ssd': 'physical_ssd',
         'pinned_hit': 'pinned', 'none': 'no_cache', 'no_cache': 'no_cache', 'baseline': 'page_cache'}
SCENARIOS = ('identical_prompt', 'same_docs_new_query', 'reordered_or_replaced')
DEFERRED = {
    'A2': '文档复用率与部分命中矩阵，依赖最终在线路径。',
    'A3': '共享热点与混合文档并发扩展，依赖活跃度与调度验证。',
    'A5': '首次构建、持续复用和摊销，依赖在线 miss 路径冻结。',
    'A6': '有限 pinned 容量、准入与淘汰，依赖文档级在线管理。',
    'A8': '动态文档端到端，依赖 Phase 11 增量失效和 Phase 12 主动刷新。',
}


def num(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def quantile(values, p):
    if not values:
        return None
    seq = sorted(values)
    index = (len(seq) - 1) * p
    lower = int(index)
    return seq[lower] + (seq[min(lower + 1, len(seq) - 1)] - seq[lower]) * (index - lower)


def field(row, *names):
    return next((row[k] for k in names if row.get(k) not in (None, '', 'NA')), None)


def write_csv(path, rows, columns=()):
    columns = tuple(dict.fromkeys([*columns, *(k for row in rows for k in row)]))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: 'NA' if row.get(key) is None else (
                json.dumps(row[key], ensure_ascii=False, separators=(',', ':'))
                if isinstance(row[key], (dict, list, tuple)) else row[key]) for key in columns})


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def experiment(row, tag):
    label = field(row, 'experiment_id', 'experiment', 'stage')
    for candidate in (str(label or ''), tag):
        match = re.search(r'(?<![a-z0-9])(A0|Q1|A1|A4|A7)(?!\d)', candidate, re.I)
        if match:
            return match.group(1).upper()
    return str(label or 'unclassified')


def normalize(original, config, path, root, line):
    source = {**config, **original}
    tag = path.parent.name
    row = {k: field(source, k, *ALIASES.get(k, ())) for k in SCHEMA}
    row['experiment_id'] = experiment(source, path.parent.relative_to(root).as_posix())
    method = str(field(source, 'method', 'variant') or '')
    match = re.search(r'(?<!\w)(M[0-5])(?!\d)', tag, re.I)
    row['method'] = METHODS.get(method.lower(), method.upper()) if method else (match.group(1).upper() if match else 'NA')
    row['run_id'] = row['run_id'] or tag
    row['status'] = str(row['status'] or 'unknown').lower()
    if row['status'] in ('success', 'completed'):
        row['status'] = 'ok'
    row['output_tokens'] = len(row['output_tokens']) if isinstance(row['output_tokens'], list) else row['output_tokens']
    span = field(source, 'spans', 'document_spans')
    length = field(source, 'nominal_doc_tokens', 'doc_length', 'tokens_per_doc', 'doc_tokens_each',
                   'document_tokens_each')
    if not num(length):
        match = re.search(r'(?<!\d)(512|2048|4096)(?!\d)', tag)
        lengths = field(source, 'document_lengths')
        if match:
            length = int(match.group())
        elif isinstance(lengths, list) and len(set(lengths)) == 1:
            length = lengths[0]
        elif isinstance(span, list) and span and all(isinstance(s, dict) and 'start' in s and 'end' in s for s in span):
            lengths = [s['end'] - s['start'] for s in span]
            length = lengths[0] if len(set(lengths)) == 1 else None
            row['doc_tokens'] = row['doc_tokens'] if row['doc_tokens'] is not None else sum(lengths)
        elif row['experiment_id'] in ('A1', 'A4') and num(row['doc_tokens']) in (1536, 6144, 12288):
            length = int(num(row['doc_tokens']) / 3)
        elif row['experiment_id'] == 'A4':
            length = 4096
    row['doc_length'] = int(num(length)) if num(length) else None
    scenario = field(source, 'scenario', 'trace_scenario')
    row['scenario'] = scenario or next((s for s in SCENARIOS if s in str(row['trace_id'])), None)
    media = str(field(source, 'cache_condition', 'condition', 'media', 'scenario_io', 'io_state') or '').lower()
    if method.lower() == 'm4-ssd':
        media = 'physical_ssd'
    if row['experiment_id'] == 'A4' and not media:
        media = next((value for key, value in (('ssd', 'physical_ssd'), ('cold', 'physical_ssd'),
                                               ('pin', 'pinned'), ('page', 'page_cache'), ('hot', 'page_cache'))
                      if key in tag.lower()), '')
        media = media or {'M0': 'no_cache', 'M3': 'page_cache', 'M4': 'page_cache', 'M5': 'pinned'}.get(row['method'], '')
    row['cache_condition'] = MEDIA.get(media, media) or None
    row['raw_ref'] = f'{path.relative_to(root).as_posix()}:{line}'
    row['excluded_smoke'] = any(source.get(k) is True for k in ('smoke', 'warmup', 'profile_only', 'profile')) or any(
        re.search(r'(^|[_-])(smoke|warmup|profile)([_-]|$)', name.lower())
        for name in path.parent.relative_to(root).parts)
    row['io_evidence_valid'] = field(source, 'io_evidence_valid', 'io_valid', 'physical_verified', 'io_verified')
    for extra in ('engine_ttft_ms','tpot_ms','evidence_coverage','evidence_precision',
                  'logical_files_bytes','process_read_bytes','md_read_bytes','page_stats','breakdown'):
        row[extra] = original.get(extra)
    row['audit_sample'] = source.get('audit') is True or any(
        re.search(r'(^|[_-])(audit|correctness|pilot)([_-]|$)', part.lower())
        for part in path.parent.relative_to(root).parts)
    if row['experiment_id'] == 'A0':
        for detail in ('scores', 'selected', 'selected_scores', 'output_tokens',
                       'layer_sample_max_abs', 'logits_max_abs'):
            row['audit_' + detail] = source.get(detail)
    return row


def collect(root):
    result, issues = [], []
    for path in sorted((root / 'raw').rglob('rows.jsonl')):
        config_path = path.with_name('config.json')
        try:
            config = read_json(config_path) if config_path.is_file() else {}
        except (OSError, ValueError) as error:
            issues.append(dict(raw_ref=config_path.relative_to(root).as_posix(), reason=str(error)))
            config = {}
        if not isinstance(config, dict):
            config = {}
        with path.open(encoding='utf-8-sig') as stream:
            for line, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                try:
                    record = json.loads(text)
                    if not isinstance(record, dict):
                        raise ValueError('expected JSON object')
                    result.append(normalize(record, config, path, root, line))
                except (ValueError, TypeError) as error:
                    issues.append(dict(raw_ref=f'{path.relative_to(root).as_posix()}:{line}', reason=str(error)))
    return result, issues


def key(row):
    exp = row['experiment_id']
    return (exp, row['method'], row['doc_length'] if exp in ('A1', 'A4') else None,
            row['cache_condition'] if exp == 'A4' else None, row['scenario'] if exp == 'A7' else None)


def valid_latency(row):
    value = num(row['ttft_ms'])
    if row['status'] != 'ok' or value is None or value < 0:
        return False
    if row['experiment_id'] == 'A4' and row['cache_condition'] in ('physical_ssd', 'page_cache', 'pinned'):
        return row['io_evidence_valid'] is True
    return True


def make_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if not row['excluded_smoke']:
            groups[key(row)].append(row)
    return groups


def summarize(groups):
    summary = []
    for seq, (cell, rows) in enumerate(sorted(groups.items(), key=lambda item: str(item[0])), 1):
        exp, method, length, media, scenario = cell
        good = [r for r in rows if valid_latency(r)]
        entry = dict(row_id=f'S{seq:03d}', experiment_id=exp, method=method, doc_length=length, cache_condition=media,
                     scenario=scenario, attempted=len(rows), success=sum(r['status']=='ok' for r in rows),
                     verified_timing=len(good), failures=sum(r['status']!='ok' for r in rows),
                     raw_sources=sorted({r['raw_ref'].rsplit(':', 1)[0] for r in rows}))
        for metric in ('ttft_ms','e2e_ms','prefill_ms','pass1_ms','pass2_ms','h2d_ms','h2d_bytes','rope_ms',
                       'pinned_fill_ms','pinned_bytes','ssd_read_bytes','peak_gpu_allocated_bytes','doc_hit_tokens',
                       'prefix_hit_tokens','selected_recompute_tokens'):
            values = [value for r in good if (value := num(r.get(metric))) is not None]
            entry[metric + '_p50'] = quantile(values, .50)
            if metric in ('ttft_ms','e2e_ms','prefill_ms'):
                entry[metric + '_p95'] = quantile(values, .95)
        for metric in ('f1', 'em'):
            scores = [value for r in rows if r['status']=='ok' and (value := num(r[metric])) is not None]
            entry[f'{metric}_success_pct'] = 100*mean(scores) if scores else None
        summary.append(entry)
    return summary


def intended():
    cells = []
    for method in ('M3', 'M4', 'M5'):
        cells.append((('A0', method, None, None, None), 5))
    cells.extend((('Q1', method, None, None, None), 150) for method in ('M0', 'M4'))
    cells.extend((('A1', method, size, None, None), 20) for size in (512, 2048, 4096)
                 for method in ('M0','M1','M2','M4'))
    cells.extend((('A4', method, 4096, media, None), 20) for method, media in (
        ('M0','no_cache'), ('M3','page_cache'), ('M4','physical_ssd'), ('M4','page_cache'), ('M5','pinned')))
    cells.extend((('A7', method, None, None, scenario), 5) for scenario in SCENARIOS for method in ('M1','M2','M4'))
    return cells


def status_table(root, groups):
    overrides_path = root / 'status_overrides.csv'
    overrides = []
    if overrides_path.is_file():
        with overrides_path.open(encoding='utf-8-sig', newline='') as stream:
            overrides = list(csv.DictReader(stream))
    result = []
    for cell, target in intended():
        exp, method, length, media, scenario = cell
        rows = groups.get(cell, [])
        if exp == 'A0' and any(r['audit_sample'] for r in rows):
            rows = [r for r in rows if r['audit_sample']]
        valid = sum(valid_latency(r) or (exp=='A0' and r['status']=='ok') for r in rows)
        state = 'complete' if valid >= target else 'partial' if rows else 'blocked'
        if rows and not valid and all(row['status'] == 'blocked' for row in rows):
            state = 'blocked'
        if exp == 'A4' and media == 'physical_ssd' and not valid:
            state = 'blocked'
        reason = None
        if state != 'complete':
            errors = sorted({str(r['error_reason']) for r in rows if r['error_reason']})
            reason = '。'.join(errors) if errors else '未发现原始记录，原因待验收' if not rows else '有效观测不足目标数'
        for override in overrides:
            if override.get('experiment_id') != exp or override.get('method') not in ('', None, method):
                continue
            if any(override.get(k) not in ('', None, str(v)) for k,v in (
                ('doc_length', length), ('cache_condition', media), ('scenario', scenario))):
                continue
            if state != 'complete' and override.get('status'):
                state, reason = override['status'], override.get('reason') or reason
        result.append(dict(experiment_id=exp, method=method, doc_length=length, cache_condition=media,
                           scenario=scenario, target=target, attempted=len(rows), valid=valid,
                           status=state, reason=reason))
    for exp, reason in DEFERRED.items():
        override = next((r for r in overrides if r.get('experiment_id')==exp and not r.get('method')), {})
        result.append(dict(experiment_id=exp, method=None, status=override.get('status') or 'deferred',
                           reason=override.get('reason') or reason))
    return result


def manifest_ids(root):
    path = root / 'manifest' / 'q1.json'
    if not path.is_file():
        return set()
    rows = read_json(path)
    if isinstance(rows, dict):
        rows = rows.get('cases', rows.get('samples', []))
    return {str(field(row, 'id', 'question_id', 'sample_id')) if isinstance(row, dict) else str(row) for row in rows}


def quality(root, rows):
    expected = manifest_ids(root)
    unique = defaultdict(list)
    for row in rows:
        if row['experiment_id']=='Q1' and not row['excluded_smoke'] and row['sample_id'] is not None:
            unique[row['method'], str(row['sample_id'])].append(row)
    seen = {question for method, question in unique if method in ('M0', 'M4')}
    universe = expected or seen
    audits, scored = [], []
    for question in sorted(universe):
        pair = [unique[method, question] for method in ('M0','M4')]
        out = dict(sample_id=question, m0_state='missing', m4_state='missing', paired=False)
        values = []
        for name, observed in zip(('m0','m4'), pair, strict=True):
            if len(observed) != 1:
                out[name+'_state'] = 'duplicate' if observed else 'missing'
                values.append(None)
                continue
            row = observed[0]
            out[name+'_state'], out[name+'_raw'] = row['status'], row['raw_ref']
            scores = tuple(num(row[k]) for k in ('em','f1')) if row['status']=='ok' else (0.0, 0.0)
            if row['status'] in ('unknown', 'skipped', 'deferred') or any(v is None or not 0<=v<=1 for v in scores):
                values.append(None)
            else:
                values.append(scores)
                out[name+'_em'], out[name+'_f1'] = scores
        if all(v is not None for v in values):
            out['paired'] = True
            scored.append(values)
        audits.append(out)
    ci = dict(target=150, manifest_n=len(expected), attempted_ids=len(seen),
              off_manifest=len(seen-expected) if expected else None, paired_n=len(scored),
              successful_pairs=sum(a['m0_state']==a['m4_state']=='ok' and a['paired'] for a in audits))
    if scored:
        for index, metric in enumerate(('em','f1')):
            left, right = zip(*[(a[index],b[index]) for a,b in scored], strict=True)
            diff = [100*(b-a) for a,b in zip(left,right,strict=True)]
            rng = random.Random(312)
            boots = [mean(rng.choices(diff, k=len(diff))) for _ in range(10000)]
            ci.update({f'm0_{metric}_pct': 100*mean(left), f'm4_{metric}_pct':100*mean(right),
                       f'{metric}_delta_pp':mean(diff), f'{metric}_ci_low_pp':quantile(boots,.025),
                       f'{metric}_ci_high_pp':quantile(boots,.975)})
    gate = '未验证'
    if scored:
        if min(ci['f1_ci_high_pp'],ci['em_ci_high_pp']) < -2:
            gate = '当前配对显示至少一项质量下降超过界值'
        elif len(scored)==len(expected)==150 and min(ci['f1_ci_low_pp'],ci['em_ci_low_pp'])>=-2:
            gate = '达到非劣效界值'
        else:
            gate = '非劣效证据不足'
    ci['quality_gate'] = gate
    return ci, audits


def audit_a0(rows):
    seen = defaultdict(dict)
    for row in rows:
        if row['experiment_id'] == 'A0' and row['audit_sample'] and row['status']=='ok' and row['sample_id']:
            seen[row['method']][row['sample_id']] = row
    evidence = []
    for method in ('M4','M5'):
        for question in sorted(seen['M3'].keys() & seen[method].keys()):
            base, test = seen['M3'][question], seen[method][question]
            row = dict(method=method, sample_id=question, baseline_raw=base['raw_ref'], test_raw=test['raw_ref'])
            for item in ('scores','selected','selected_scores','output_tokens'):
                old, new = base['audit_'+item], test['audit_'+item]
                row[item+'_equal'] = (old==new) if old is not None and new is not None else None
            layer = test['audit_layer_sample_max_abs']
            row['layer_sample_max_abs'] = max(layer.values()) if isinstance(layer, dict) and layer else None
            row['logits_max_abs'] = test['audit_logits_max_abs']
            evidence.append(row)
    return evidence


def same_trace(old, new):
    # A point estimate is comparable only if both sets carry the same sample IDs.
    left = {r['sample_id']:r['prompt_hash'] for r in old if valid_latency(r)}
    right = {r['sample_id']:r['prompt_hash'] for r in new if valid_latency(r)}
    return bool(left) and None not in left and left.keys() == right.keys() and all(
        (not left[q] or not right[q] or left[q] == right[q]) for q in left)


def annotate_speedups(summary, groups):
    lookup = {key(row):row for row in summary}
    for row in summary:
        if row['experiment_id'] != 'A1' or row['method']=='M0' or not row['ttft_ms_p50']:
            continue
        control = ('A1','M0',row['doc_length'],None,None)
        base = lookup.get(control)
        if base and base['ttft_ms_p50'] and same_trace(groups[control], groups[key(row)]):
            row['speedup_vs_m0'] = base['ttft_ms_p50']/row['ttft_ms_p50']
            row['drop_pct_vs_m0'] = 100*(1-row['ttft_ms_p50']/base['ttft_ms_p50'])
            row['baseline_row_id'] = base['row_id']


def run_windows(rows):
    windows = defaultdict(list)
    for row in rows:
        if not row['excluded_smoke']:
            windows[row['run_id']].append(row)
    results = []
    for run, trials in sorted(windows.items()):
        timed = [(a,b) for r in trials if (a:=num(r['arrival_ts'])) is not None and
                 (b:=num(r['finish_ts'])) is not None and b>=a]
        elapsed = max(b for _,b in timed)-min(a for a,_ in timed) if timed else None
        good = [r for r in trials if r['status']=='ok']
        results.append(dict(run_id=run, submitted=len(trials), successful=len(good),
                            measured_timestamps=len(timed), observation_span_s=elapsed,
                            successful_requests_per_s=len(good)/elapsed if elapsed else None,
                            note='从首请求到最后结束的单请求观测窗，混合运行可包含多种方法、准备和空闲间隙。'))
    return results


def profile_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['experiment_id']=='A4' and row['excluded_smoke'] and valid_latency(row) and isinstance(row['breakdown'],dict):
            for metric, value in row['breakdown'].items():
                if num(value) is not None:
                    groups[row['method'],row['cache_condition'],metric].append((num(value),row['raw_ref']))
    return [dict(method=method, cache_condition=condition, metric=metric, n=len(values),
                 median_ms=quantile([v for v,_ in values],.5), raw_refs=[path for _,path in values])
            for (method,condition,metric),values in sorted(groups.items(),key=lambda item:str(item[0]))]


def figures(root, summary, quality_result, profile):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as error:
        return [f'绘图依赖不可用（{error}）。']

    notes = []

    def save(fig, name):
        for suffix in ('svg','pdf'):
            fig.savefig(root/'figures'/f'{name}.{suffix}', bbox_inches='tight')
        plt.close(fig)

    a1 = [r for r in summary if r['experiment_id']=='A1' and r['doc_length'] and r['ttft_ms_p50'] is not None]
    if a1:
        fig, ax = plt.subplots(figsize=(7,4))
        for method in sorted({r['method'] for r in a1}):
            seq = sorted((r for r in a1 if r['method']==method), key=lambda r:r['doc_length'])
            x = [3*r['doc_length'] for r in seq]
            ax.plot(x, [r['ttft_ms_p50'] for r in seq], 'o-', label=f'{method} P50')
            ax.plot(x, [r['ttft_ms_p95'] for r in seq], 'o--', label=f'{method} P95', alpha=.75)
        ax.set(xticks=sorted({3*r['doc_length'] for r in a1}), xlabel='Document tokens per request',
               ylabel='TTFT (ms)', title='B1  End-to-end latency by input size')
        ax.legend(ncol=2, fontsize=8)
        ax.grid(alpha=.23)
        save(fig, 'Fig_B1')
    else:
        notes.append('Fig B1 缺少可绘制的 A1 数据。')

    a4 = [r for r in summary if r['experiment_id']=='A4' and r['ttft_ms_p50'] is not None]
    if a4:
        fig, ax = plt.subplots(figsize=(8,4))
        labels = [f"{r['method']}\n{r['cache_condition']}\nn={r['verified_timing']}" for r in a4]
        x = list(range(len(a4)))
        ax.bar([i-.18 for i in x], [r['ttft_ms_p50'] for r in a4], width=.36, label='P50')
        ax.bar([i+.18 for i in x], [r['ttft_ms_p95'] for r in a4], width=.36, label='P95')
        ax.set(xticks=x, xticklabels=labels, ylabel='TTFT (ms)', title='B3  Verified I/O conditions')
        ax.legend()
        save(fig, 'Fig_B3')
    else:
        notes.append('Fig B3 缺少已验证的 A4 计时。')

    if profile:
        fig, ax = plt.subplots(figsize=(8,max(4,len(profile)*.18)))
        labels = [f"{r['method']}/{r['cache_condition']} {r['metric']} (n={r['n']})" for r in profile]
        indices = list(range(len(profile)))
        ax.barh(indices,[r['median_ms'] for r in profile],color='#237183')
        ax.set(yticks=indices,yticklabels=labels,xlabel='Observed stage median (ms)',
               title='B3 components  Independent profiler runs')
        ax.tick_params(axis='y', labelsize=6)
        ax.invert_yaxis()
        save(fig, 'Fig_B3_components')
    else:
        notes.append('A4 分项时间见原始 profiling 日志，暂无可绘制的已验证分项。')

    if quality_result['paired_n']:
        qual = {r['method']:r for r in summary if r['experiment_id']=='Q1'}
        points = [(method, qual[method]['ttft_ms_p50'], quality_result[method.lower()+'_f1_pct'])
                  for method in ('M0','M4') if method in qual and qual[method]['ttft_ms_p50'] is not None]
        if points:
            fig, ax = plt.subplots(figsize=(6,4))
            for method, ttft, score in points:
                ax.scatter([ttft], [score], label=method)
            ax.set(xlabel='TTFT P50 (ms)', ylabel='Paired answer F1 (%)',
                   title=f"Q1  Independent QA, {quality_result['paired_n']} pairs")
            ax.set_ylim(0,100)
            ax.legend()
            save(fig, 'Fig_Q1_quality_ttft')
        fig, ax = plt.subplots(figsize=(6,3))
        for index, metric in enumerate(('em','f1')):
            lo, mid, hi = [quality_result[metric+'_'+tail] for tail in ('ci_low_pp','delta_pp','ci_high_pp')]
            ax.hlines(index, lo, hi)
            ax.scatter([mid],[index])
        ax.axvline(-2, color='#a33', ls='--', label='Predeclared -2 pp margin')
        ax.set(yticks=[0,1], yticklabels=['EM','F1'], xlabel='M4 minus M0 (percentage points)',
               title='Paired bootstrap 95% intervals')
        ax.legend()
        save(fig, 'Fig_Q1_noninferiority')
    else:
        notes.append('Q1 图缺少可配对评分数据。')
    return notes


def display(value, digits=2):
    if value is None:
        return 'NA'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def performance_lines(summary, stages):
    chosen = [r for r in summary if r['experiment_id'] in stages]
    if not chosen:
        return ['该阶段的原始记录尚未入库。']
    lines = ['| 汇总行 | 阶段 / 方法 | 每篇 token / 条件 / 场景 | 成功 / 尝试 | 有效计时 | TTFT P50/P95 (ms) |',
             '|---|---|---|---:|---:|---:|']
    for r in chosen:
        dimensions = ' / '.join(str(r[k]) for k in ('doc_length','cache_condition','scenario') if r[k] is not None) or 'NA'
        timing = ' / '.join(display(r[k]) for k in ('ttft_ms_p50','ttft_ms_p95'))
        lines.append(f"| {r['row_id']} | {r['experiment_id']} / {r['method']} | {dimensions} | "
                     f"{r['success']} / {r['attempted']} | {r['verified_timing']} | {timing} |")
    return lines


def quality_lines(result):
    lines = [f"独立题集目标 150 道，manifest 含 {result['manifest_n']} 道题，已有 {result['paired_n']} 道有效配对，"
             f"其中两种方法均成功 {result['successful_pairs']} 道。验收判断为**{result['quality_gate']}**。"]
    if result['paired_n']:
        lines.extend(['', '| 指标 | Full Prefill M0 | 冻结候选 M4 | 配对差值 | 95% CI |',
                      '|---|---:|---:|---:|---|'])
        for metric in ('em','f1'):
            lines.append(f"| {metric.upper()} | {result['m0_'+metric+'_pct']:.2f}% | {result['m4_'+metric+'_pct']:.2f}% | "
                         f"{result[metric+'_delta_pp']:+.2f} pp | [{result[metric+'_ci_low_pp']:+.2f}, "
                         f"{result[metric+'_ci_high_pp']:+.2f}] pp |")
    lines.extend(['', '配对 bootstrap 使用 10,000 次重采样和固定种子 312。执行失败按预定规则计零，未执行与重复的记录单列。',
                  '非劣效界值为 EM、F1 各 −2 个百分点。已成功请求的质量均值另见 `summary/summary.csv`。',
                  '逐题配对、缺失状态及数据引用见 `summary/q1_pairs.csv`。'])
    return lines


def write_reports(root, summary, results, status, audit, issues, plot_notes):
    states = defaultdict(int)
    for row in status:
        states[row['status']] += 1
    status_text = '、'.join(f'{name} {count} 格' for name,count in sorted(states.items()))
    base = ['# DocCache Phase 10A 实验报告', '',
            '本轮冻结普通数据路径 M4 为主候选，M5 仅作为预填充 pinned 命中的受控对照。',
            f'配置验收为 {status_text}。每格的原始记录或阻塞理由见 `status.csv`。', '',
            '## A0 正确性检查', '']
    for method in ('M4','M5'):
        rows = [r for r in audit if r['method']==method]
        matched = sum(all(r[name] is True for name in ('scores_equal','selected_equal','output_tokens_equal')) and
                      r['layer_sample_max_abs']==0 and r['logits_max_abs']==0 for r in rows)
        base.append(f'- {method} 对 M3 已确认 {matched}/{len(rows)} 道题同时通过完整分数向量、Top-K、生成 token 与抽样数值一致性。')
    base += ['', '逐题证据及原始路径见 `summary/a0_correctness.csv`。开发集计时另见对应汇总行。',
             '硬件与版本见 `manifest/environment.txt`，跨设备复测差异及前次缺题根因见 `manifest/a0_audit_notes.txt`。',
             '独立抽样的排除名单、文档布局与覆盖审计见 `manifest/workload_manifest.json`。', '',
             '## Q1 独立质量', '', *quality_lines(results), '', '## A1、A4 与 A7', '',
             *performance_lines(summary, ('A1','A4','A7')), '',
             'A4 的物理 SSD 与热页计时要求原始行显式通过缓存状态和 I/O 证据校验。A1 加速比仅在同样本计时集合可核对时计算。',
             'TTFT 来自各运行配置中记录的客户端或进程内流式边界。进程内首 token 未包含生产网络传输。',
             'P95 为少量代表点描述统计。每个汇总行保留原始文件引用，分项事件跨度可重叠。',
             '性能结果是冻结 15% 重算配置的测量。Q1 非劣效证据不足，性能数据只能作为该质量条件下的基础结果。',
             '分项记录见 `summary/a4_components.csv`。每轮观测窗、请求数与成功数见 `summary/run_windows.csv`。', '',
             '## 限制与异常', '',
             f'原始解析异常 {len(issues)} 条，详见 `summary/parse_issues.csv`。缺失指标按 NA 导出。',
             '10A 未执行 A2、A3、A5、A6、A8。任何无支持的论文主张在 10B 记录为待验证。', *plot_notes]
    partial = ['# 论文第五章 B 节基础结果草稿', '',
               '本节以冻结的 15% 预算和 32 层打分作为基础验证对象，短期请求保持同一 Prompt 和所述缓存状态。',
               '表内汇总行可通过 `summary/summary.csv` 回溯到逐请求 JSONL。', '',
               *quality_lines(results), '', *performance_lines(summary, ('A1','A4','A7')), '',
               '数据限定于当前机器、冻结的模型和缓存条件。双遍共享是请求级 GPU KV 复用。',
               '独立质量检验未达到预设非劣效门槛，因此表中延迟差异只描述本次固定重算配置。',
               'M5 的预填充成本和锁页容量见 A4 记录，在线 pinned 混合文档机制要在 10B 单独验收。']
    handoff = ['# Phase 10B 交接', '', '## 可复用范围', '',
               '在源码、模型、Tokenizer、硬件、请求输入、计时边界和缓存层条件一致时，可引用 A0、Q1、A1、A4、A7 对应的通过项。',
               '任何路径改变后的端到端速度比较应同轮复测。混合文档缓存命中与动态更新不沿用受控 pinned 结果。', '',
               '## 剩余实验', '', *(f'- **{exp}**。{reason}' for exp,reason in DEFERRED.items()), '',
               '## 研发接口', '',
               '- Phase 11 记录源文档和版本快照、内容 hash 差集、变长编辑边界及多层缓存失效。',
               '- Phase 12 对后台任务提供版本校验、预算、前台优先、取消、原子发布及 miss 回退。',
               '- Phase 10B 补录实际活跃度和排队、物理块设备 I/O、缓存选择与填充证据，完成最终 A8 前先通过 Phase 11/12 验收。']
    for name, lines in [('phase10a_report.md', base),('paper_B_partial_draft.md',partial),('phase10b_handoff.md',handoff)]:
        (root/'report'/name).write_text('\n'.join([*lines,'']), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Phase 10A experiment directory')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    for name in ('summary','report','figures'):
        (root/name).mkdir(exist_ok=True)
    rows, issues = collect(root)
    groups = make_groups(rows)
    summary = summarize(groups)
    annotate_speedups(summary, groups)
    status = status_table(root, groups)
    results, audits = quality(root, rows)
    a0 = audit_a0(rows)
    profile = profile_rows(rows)
    write_csv(root/'summary'/'requests.csv', rows, SCHEMA)
    write_csv(root/'summary'/'summary.csv', summary, ('row_id','experiment_id','method','attempted'))
    write_csv(root/'summary'/'q1_paired_quality.csv', [results])
    write_csv(root/'summary'/'q1_pairs.csv', audits, ('sample_id','m0_state','m4_state','paired'))
    write_csv(root/'summary'/'a0_correctness.csv', a0, ('method','sample_id','baseline_raw','test_raw'))
    write_csv(root/'summary'/'run_windows.csv', run_windows(rows), ('run_id','submitted','successful'))
    write_csv(root/'summary'/'a4_components.csv', profile, ('method','cache_condition','metric','n','median_ms'))
    write_csv(root/'summary'/'parse_issues.csv', issues, ('raw_ref','reason'))
    write_csv(root/'status.csv', status, ('experiment_id','method','status','reason'))
    try:
        notes = figures(root, summary, results, profile)
    except (RuntimeError, ValueError, OSError) as error:
        notes = [f'部分图表生成失败（{error}）。原始记录与统计已保存。']
    write_reports(root, summary, results, status, a0, issues, notes)
    print(f'{len(rows)} raw rows, {len(summary)} summary rows, {results["paired_n"]} Q1 pairs, {len(issues)} parse issues')


if __name__ == '__main__':
    main()
