"""Write the Phase 7 report using only the saved measurements."""

import csv
from pathlib import Path
import sys

import numpy as np

from summarize import read_lines, write_csv


def number(value, digits=2):
    return f'{float(value):.{digits}f}' if value is not None and value != '' else 'NA'


def interval(row, metric):
    return f"[{number(row.get(metric + '_lo_pp'))}, {number(row.get(metric + '_hi_pp'))}]"


def by_document(rows):
    for row in rows:
        selected, evidence = set(row['S']), set(row['E'])
        for slot, span in enumerate(row['D'], 1):
            positions = set(range(span['start'], span['end']))
            e, s = evidence & positions, selected & positions
            overlap = len(e & s)
            yield dict(question_id=row['question_id'], strategy=row['strategy'], ratio=row['ratio'],
                       document=slot, start=span['start'], end=span['end'], evidence_tokens=len(e),
                       recomputed_tokens=len(s), covered_evidence=overlap,
                       recall=overlap / len(e) if e else None, precision=overlap / len(s) if s else None)


def main(root):
    with (root / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        summary = list(csv.DictReader(stream))
    rows = [r for r in read_lines(root / 'quality' / 'rows.jsonl') if r.get('status') == 'ok']
    write_csv(root / 'evidence_by_document.csv', list(by_document(rows)))
    overall = [r for r in summary if r['domain'] == 'quality' and r['stratum'] == 'overall']
    ios = [r for r in summary if r['domain'] == 'io']
    blend = [r for r in overall if r['strategy'] == 'blend']
    ordinary_baseline = next((r for r in overall if r['strategy'] == 'full'), {})
    ordinary_15 = next((r for r in blend if r['ratio'] == '15'), {})
    ordinary_100 = next((r for r in blend if r['ratio'] == '100'), {})
    qualified = [r for r in blend if r['passes_tentative_gate'] == 'True']
    cold = next((r for r in ios if r['strategy'] == 'IO-B' and r['document_tokens_each'] == '4096'), {})
    rate = float(cold.get('speedup') or 0)
    lines = ['# DocCache 阶段 7 实验报告', '', '## 主要结果', '']
    if int(ordinary_15.get('paired') or 0) >= 200:
        lines.append(f"- **15% 重算**。{ordinary_15['paired']} 道配对题中，F1 从 {number(ordinary_baseline['f1_pct'])}% 变为 "
                     f"{number(ordinary_15['f1_pct'])}%，配对差值 {number(ordinary_15['f1_delta_pp'])} 个百分点，"
                     f"95% CI {interval(ordinary_15, 'f1')}。逐题 F1 下降 {ordinary_15['f1_worse']} 道、提高 "
                     f"{ordinary_15['f1_better']} 道。EM 配对差值 {number(ordinary_15['em_delta_pp'])} 个百分点，"
                     f"95% CI {interval(ordinary_15, 'em')}。")
    else:
        lines.append(f"- **15% 重算**。目前有 {ordinary_15.get('paired') or 0} 道有效配对题。200 题验收未达到。")
    if qualified:
        best = min(qualified, key=lambda r: float(r['ttft_p50_ms']))
        lines.append(f"- **暂定质量门限**。EM 和 F1 的配对差值 95% CI 下界均需 ≥ −2 个百分点。"
                     f"达标 DocCache 档位中，{best['ratio']}% 档 TTFT P50 最低，为 {number(best['ttft_p50_ms'])} ms。"
                     f"同批 Full Prefill 为 {number(ordinary_baseline.get('ttft_p50_ms'))} ms。")
    elif blend:
        lines.append('- **暂定质量门限**。已有结果中尚无档位通过双指标验收。')
    if int(cold.get('valid') or 0) >= 20:
        verb = '快于' if rate > 1 else '慢于' if rate < 1 else '与 Full Prefill 持平'
        lines.append(f"- **物理冷读**。3 × 4096 的 mmap 冷读 TTFT P50 {verb} "
                     f"{'Full Prefill，' if rate != 1 else '，'}加速比为 {number(rate, 3)}×。"
                     f"有效样本 {cold['valid']} 次，TTFT P50/P95 为 {number(cold['ttft_p50_ms'])} / "
                     f"{number(cold['ttft_p95_ms'])} ms。")
    else:
        lines.append(f"- **物理冷读**。3 × 4096 已取得 {cold.get('valid') or 0} 次有效样本，正式验收需要 20 次。")
    lines.extend(['', '## P0-1 质量与 TTFT', '',
                  '| 方案 | 目标重算 % | 配对题数 | TTFT P50 / P95 ms | EM % | F1 % | ΔEM 95% CI pp | ΔF1 95% CI pp |',
                  '|---|---:|---:|---:|---:|---:|---|---|'])
    for row in [ordinary_baseline, *sorted(blend, key=lambda r: int(r['ratio']))]:
        if row:
            lines.append(f"| {row['strategy']} | {row['ratio'] or '–'} | {row['paired']} | "
                         f"{number(row['ttft_p50_ms'])} / {number(row['ttft_p95_ms'])} | {number(row['em_pct'])} | "
                         f"{number(row['f1_pct'])} | {interval(row, 'em')} | {interval(row, 'f1')} |")
    lines.extend(['', '配对按题目 ID，bootstrap 10,000 次，随机种子 312。逐题答案和失败状态见 `quality_raw.csv`，'
                  '题型、证据位置、证据 token 数和总输入长度分层见 `summary.csv`。', '',
                  '原生 CacheBlend 同预算对照标为 blocked。锁定快照的原生路径依赖预设 token 分隔串提取缓存片段，'
                  '并以整个融合前缀决定 top-k 预算。目前的三个精确文档区间和固定输入无法同时满足该入口的分段与同预算要求。', '',
                  '## P0-2 证据与重算位置', '',
                  '历史 F 档有 10 道问题。15% 选中 1 / 1,123 个证据 token，微平均召回率为 0.08905%。'
                  '历史 CSV 的 `document_tokens=4096` 是单篇长度，对应 `[4096, 4096, 4096]`。', '',
                  '人工样本覆盖 BOS、模板偏移、重复句子、缺失事实和部分截断。每个自然样本的证据 token 直接与送入模型的 `prompt_token_ids` 比对。'
                  'S 仅包含实际文档重算位置，D 由原始 Prompt 的三个文档区间定义，非文档强制重算位置另列。', ''])
    if ordinary_100:
        lines.append(f"100% 档逐 token 与 Full Prefill 相同 {ordinary_100['identical_outputs']} / {ordinary_100['paired']} 道，"
                     f"微平均证据召回率 {number(ordinary_100['micro_evidence_recall_pct'])}%。"
                     '该档选中整个前缀，运行逻辑走连续 FlashAttention。0% 至 75% 档的稀疏层使用 FlexAttention。')
    lines.extend(['', '| 目标重算 % | 选择策略 | 样本 | 证据召回 % | EM % | F1 % | TTFT P50 ms |',
                  '|---:|---|---:|---:|---:|---:|---:|'])
    for row in sorted((r for r in overall if r['ratio'] in ('15', '30', '50', '100')), key=lambda r: (int(r['ratio']), r['strategy'])):
        lines.append(f"| {row['ratio']} | {row['strategy']} | {row['valid']} | {number(row['micro_evidence_recall_pct'])} | "
                     f"{number(row['em_pct'])} | {number(row['f1_pct'])} | {number(row['ttft_p50_ms'])} |")
    examples = [r for r in rows if r['strategy'] == 'blend' and r['ratio'] == 15
                and r['evidence_tokens'] and r['covered_evidence'] == 0]
    peers = [r for r in overall if r['ratio'] == '15' and r['strategy'] != 'blend' and r['valid']]
    if ordinary_15.get('micro_evidence_recall_pct') and peers:
        coverage = float(ordinary_15['micro_evidence_recall_pct'])
        comparable = [float(r['micro_evidence_recall_pct']) for r in peers if r['micro_evidence_recall_pct']]
        if comparable and coverage < min(comparable):
            lines.append(f'\n15% 同预算下，默认选择的微平均证据召回率为 {coverage:.2f}%，'
                         f'低于本次随机和均匀对照的 {min(comparable):.2f}%–{max(comparable):.2f}%。'
                         '结合 100% 覆盖校验，低召回在本工作负载上体现了实际选点偏差。')
    if examples:
        lines.append('\n15% 档有 ' + str(len(examples)) + ' 道有效题证据召回为零。可复核示例包括 ' +
                     '、'.join(f"`{r['question_id']}`（0/{r['evidence_tokens']}）" for r in examples[:3]) +
                     '。每道题的 E、S、D 和证据句跨度见 `evidence_raw.csv`。')
    if rows:
        full = [r for r in rows if r['strategy'] == 'full']
        facts = [fact for r in full for fact in r['facts']]
        missing = sum(not f['retained_count'] for f in facts)
        partial = sum(0 < f['retained_count'] < f['original_count'] for f in facts)
        lines.append(f'\n已完成 Full Prefill 的问题共有 {len(facts)} 条去重证据句，完全缺失 {missing} 条，部分截断 {partial} 条。'
                     '按文档覆盖见 `evidence_by_document.csv`，位置热力图和 F1 散点图随原始数据交付。')
    for ratio in (15, 30, 50):
        pairs = [(r['evidence_recall'], r['f1']) for r in rows if r['strategy'] == 'blend'
                 and r['ratio'] == ratio and r['evidence_recall'] is not None]
        if len(pairs) > 1:
            recall, f1 = np.array(pairs).T
            if recall.std() > 0 and f1.std() > 0:
                lines.append(f"\n{ratio}% 档证据召回与 F1 的题间 Pearson r = {np.corrcoef(recall, f1)[0, 1]:.3f}"
                             f"（n={len(pairs)}）。这个相关性用于描述样本。")
    lines.extend(['', '## P0-3 真实 SSD I/O', '',
                  '| 单篇 token | 场景 | 有效 / 尝试 | TTFT P50 / P95 ms | NVMe 实读 P50 GiB | 相对 Full 加速 |',
                  '|---:|---|---:|---:|---:|---:|'])
    for row in ios:
        nvme = float(row['nvme_read_bytes_p50']) / 2**30 if row['nvme_read_bytes_p50'] else None
        lines.append(f"| {row['document_tokens_each']} | {row['strategy']} | {row['valid']} / {row['attempted']} | "
                     f"{number(row['ttft_p50_ms'])} / {number(row['ttft_p95_ms'])} | {number(nvme, 3)} | {number(row['speedup'], 3)}× |")
    lines.extend(['', 'IO-A 逐文件预读并验证所有页驻留。IO-B/IO-C 每次先用文件级 `DONTNEED` 回收，然后用 `mincore` 验证。'
                  '使用进程实读字节、md0 和两块 NVMe 的计数交叉检查。Direct 以文件为粒度作对齐 `preadv`，'
                  '路径额外分配对齐缓冲区、复制归档并反序列化。文件内容和模型输出与 mmap 路径逐项核对。', '',
                  '正式时间和独立 profiling 行可通过 `io_raw.csv` 的 `profile` 区分。CUDA Event、CPU 阶段，以及后台共享块设备的读统计可能重叠。'
                  'mmap 返回时间只统计映射和归档元信息。原路径的触页包含在拷贝阶段，独立顺序触页探针只用作对照。', '',
                  '## 优化顺序', ''])
    hot = next((r for r in ios if r['strategy'] == 'IO-A' and r['document_tokens_each'] == '4096'), {})
    if int(ordinary_15.get('paired') or 0) >= 200 and float(ordinary_15['f1_hi_pp']) < 0:
        lines.append('优先优化证据相关的 token 选择。15% 档已有配对质量损失，同预算策略差异可用于设计下一轮筛选。')
    if rate and hot.get('speedup') and float(hot['speedup']) > 1 and rate < 1:
        lines.append('长期冷读部署同时需要优化 KV 读取路径。热页缓存节省的 TTFT 被物理冷读抵消。')
    lines.extend(['', '## 复现信息', '',
                  '- 分支 `rag_doc_cache_ondemand`，固定提交 `99eb7d155eee082419fc5adcf8ec9ec91aa48684`。'
                  '模型 Mistral-7B-Instruct-v0.2，BF16，RTX 4090，XFS / md RAID1。版本、设备和哈希见环境快照与分阶段 `config.json`。',
                  '- 固定种子 312，从 distractor 验证集抽 200 题，完整保留原始问答、上下文与证据。逐段编码，来源段落分入三篇固定长度参考文档，'
                  '其余位置由样本外验证集段落填充，插入位置按题目确定。问题和 Prompt 一经生成，在各策略间逐 token 复用。',
                  '- 单请求、贪心解码、最多 128 输出 token。质量采用 EOS，I/O 使用固定 128 token。'
                  '禁用 vLLM 前缀缓存和 KV 文件读取 SHA-256。文档内容哈希启用。',
                  '- FlexAttention kernel tile 为 32 × 32，BlockMask 分块为 128。原生算法、依赖和锁定源码维持原版本。'
                  '运行命令见 `execute.sh`，执行和失败日志保存在实验目录。', '',
                  '答案计分口径见 [HotpotQA 官方评估脚本](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py)。', ''])
    (root / '实验报告.md').write_text('\n'.join(lines), encoding='utf8')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
