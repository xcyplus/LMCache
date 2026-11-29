# Phase 3 CacheBlend 重算和答案质量

## 代码路径

`vllm_v1_adapter.py` 为请求预留整个 Prompt 前缀，最后一个 Prompt token
仍由 vLLM 计算。 `blend_documents` 加载或构建每份独立文档 KV，GPU connector
逐层将文档相对位置上的 K 重定位到各自绝对位置。V 搬运到相同区间。
融合只更新请求缓冲区。

首层为整条前缀计算 Q/K/V 和注意力。第二层先投影整条前缀，然后使用
当前请求 K 和从独立文档加载并重定位后的 K 的平方差，对所有文档 token
做一次全局 top-k。选中数为 `floor(文档覆盖 token 数 × 比例)`，
再加上全部非文档前缀 token。如果没有非文档位置，则保证至少一个位置。
后续层沿用这组位置。有效重算只更新这些位置的 K/V，其他文档 token 的 K/V
依旧来自各自独立 Prefill。稀疏 query 可因果访问所有在它之前的位置，
其中包括其他文档与非文档区间。

选择器使用 K 差异作为启发式，未给每篇文档、文档边界或问答证据设配额。
SSD 张量按整篇文档加载，LMCache 普通请求缓存的 chunk 边界不参与此选择。
原文档的 RoPE 重定位只恢复绝对位置，不会恢复因完整上下文产生的深层隐状态。
因此即使某个答案 token 能看到跨文档位置，注意力读取的也可能是缺少此前上下文
的 K/V。100% 时每个前缀位置都重算，并走全长 FlashAttention。
由于这个路径最终覆盖全部文档 KV，100% 的输出一致性应结合独立位置校验解读。

## 实验口径

- 数据从本地 `hotpot_dev_distractor_v1.json` 取前 40 条。以 seed 312 从
  两份支持段、答案非 yes/no 的 bridge 问题抽样。每题构造单文档、双文档、
  多文档和交错四个布局。原始支持段和标注证据保留，文档长度用同条数据
  的干扰段和其他未抽中题目的段落补足，证据插入位置随样例变化。
  多文档与交错组共享相同文档 token，交错组反转顺序并插入非文档提示。
  Phase 2 Kyoto Prompt 单独复现，主汇总排除这条诊断样例。
- 每条 Prompt 使用相同贪心解码参数和完整 Prefill 基线。预建独立 KV 后逐个
  运行九档重算与直接复用，顺序按固定 seed 打乱。直接复用诊断把选择层移到
  首层，文档 KV 各层保持原值并做位置校正，非文档 token 正常计算。生产 0%
  则仍在首层完整计算，并在第二层选取非文档 query，两者是独立策略。
- TTFT 取 vLLM V1 的请求到达至首 token 统计。Prefill 取首次调度至
  首 token 的引擎统计，含实际缓存适配。融合墙钟包含搬运和位置校正，
  层计算另用 CUDA event 统计。每篇文档的 read 时间包含 mmap 和校验，
  可能受操作系统页缓存影响。
- 同时记录选中文档 token、选择层选中的完整前缀 token、逐层注意力
  query 次数、按文档和证据标注的重算覆盖数。选中的 token 数与所有 GPU
  投影工作量并不等价。实际比例从每条记录的文档长度和选中数计算。
- EM/F1 使用仓库的短答案归一化器。首 token 和完整输出一致率均基于
  token IDs。图表汇总各布局；长度和数量分组的 TTFT 是观测比较，布局、
  长度和题目难度同时变化。样本内质量门槛为 EM、F1 各下降不超过 5 个
  百分点；另统计同时达到 90% 完整输出一致率的最低测试档。

## 复现

在有编译扩展的 LMCache 环境中运行。以下命令从仓库根目录执行。

```bash
python -c 'import json,sys; json.dump(json.load(open(sys.argv[1]))[:40], open(sys.argv[2],"w"))' \
  /path/to/hotpot_dev_distractor_v1.json /tmp/hotpot-first40.json
python examples/blend_kv_v1/phase3_sweep.py \
  --data /tmp/hotpot-first40.json --model /models/Mistral-7B-Instruct-v0.2 \
  --model-version mistral-7b-instruct-v0.2-local \
  --ssd /mnt/ssd/phase3-kv --output /tmp/phase3-results --cases 6
python examples/blend_kv_v1/phase3_report.py \
  /tmp/phase3-results/rows.jsonl /tmp/phase3-figures
```

RoPE 验证可以使用 `--cases 0 --ratios 0 15 100 --check-rope` 并指定新的
输出目录。验证在首层融合覆盖前，逐段比较加载后的 KV 与当前 Prompt 的原生
投影结果，并用人为偏移一个位置的 K 作为对照。

## RTX 4090 实测结果

测试使用 vLLM 0.10.0、PyTorch 2.7.1+cu128、Mistral-7B-Instruct-v0.2，
共 6 条 HotpotQA 问题、24 个布局和一条 Kyoto 诊断。每个 Prompt 运行
11 种策略，合计 275 条记录。HotpotQA 的 Prompt 为 581～12,540 token，
单篇文档为 512～4,096 token。每个策略在每个布局测一次。

| 策略 | TTFT p50 (ms) | EM | F1 | 首 token 一致 | 完整输出一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Prefill | 496.1 | 45.8% | 69.2% | 100% | 100% |
| Direct Reuse | 572.6 | 45.8% | 58.7% | 66.7% | 54.2% |
| CacheBlend 15% | 896.3 | 37.5% | 55.7% | 75.0% | 62.5% |
| CacheBlend 50% | 1,712.3 | 33.3% | 58.0% | 75.0% | 66.7% |
| CacheBlend 75% | 2,309.5 | 41.7% | 64.1% | 91.7% | 83.3% |
| CacheBlend 100% | 940.6 | 45.8% | 69.1% | 100% | 95.8% |

Kyoto 样例有 46 个文档位置，其中 15% 档选择 6 个位置，三篇各 2 个；
再加 62 个非文档位置，共 68 个。它输出 Paris 和 Kiyomizu-dera 的错误组合，
直接复用也产生相同错误。75% 恢复了两个正确实体，100% 恢复了基线的逐 token
输出。首层实际加载的 K 相对原生 K 的 RMS 误差为 0.35%～0.38%，人为偏移
一个位置为 31.6%～32.3%。加载的 V 的相对 RMS 误差为 0.28%～0.30%。
这支持该复现主要由稀疏修复不足引起。该检查覆盖了三段首层位置搬运。

15% 档选中了全体 HotpotQA 布局中 5.5% 的标注证据 token，普通多文档
组仅 0.7%。K 差异的排序不能保证选中证据相关位置；这些覆盖率是观察
指标，仍需同预算的对照试验来验证选择器改动。长文档高比例的稀疏路径
也有额外开销，当前实现每组查询生成显式因果掩码并读取完整 K/V。
100% 进入原生全长 FlashAttention，因而耗时低于 75% 档。

100% 档仍有一条单文档样例的完整输出不同。使用
`--cases 6 --only-case 5a85ea095542994775f606a8:single --ratios 100 --logprobs 5`
复现时，前 14 个生成 token 相同。第 15 个 token 的两个候选在 Full
Prefill 中均为 -0.74216 logprob，在 CacheBlend 中分别为 -0.80155 和
-0.67655。这个观测与不同计算路径造成近并列候选换序相符，具体数值差异
来自哪个算子仍未隔离。

按质量和输出一致性双门槛，单文档、双文档、普通多文档和交错组的
最低实测档分别为 50%、75%、100% 和 75%；汇总为 100%。组内只有
6 个样例，且质量随比例变化并不单调。建议质量优先的默认路径继续使用
Full Prefill。必须使用 DocCache 时，100% 可作为目前覆盖度最高的回退
档，并保留相对 Full Prefill 的 TTFT 和逐 token 差异说明。后续优先对比
同预算的按文档覆盖选择策略并评估稀疏 attention 成本。
