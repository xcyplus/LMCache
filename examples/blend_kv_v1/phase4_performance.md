# Phase 4 DocCache 性能剖析

## 基线剖析

基线运行时来自 `f50f5212`。GPU 是 RTX 4090，模型是
Mistral-7B-Instruct-v0.2，vLLM 为 0.10.0，KV 为 BF16。剖析选择
HotpotQA 的三文档长 Prompt（12,371 token，3 × 4,096 文档 token）。

worker 先查询各版本文档键，串行执行 mmap、归档元数据反序列化、
张量布局检查和字节级 SHA-256。mmap 创立映射，校验遍历时才访问
大部分页面。CPU 从映射取得原始张量，GPU connector 逐层复制 K/V，
按目标位置校正 RoPE。Blender 在第二层选取位置，稀疏 Attention
重算选中的 query，再把适配结果合入请求的 paged KV。

| 分项，全部文档页缓存热命中 | 15% | 75% | 100% |
| --- | ---: | ---: | ---: |
| mmap 建立及归档元数据解析（CPU ms） | 5.1 | 5.2 | 4.9 |
| SHA-256 与触页（CPU ms） | 1,151.3 | 1,143.4 | 1,124.0 |
| 显式 H2D（CUDA event ms） | 254.0 | 258.3 | 256.1 |
| 全局同步等待（CPU ms） | 2,029.5 | 7,089.2 | 1,153.2 |
| top-k 和排序（CUDA event ms） | 0.4 | 0.3 | 28.5 |
| 稀疏 / 全长 Attention（CUDA event ms） | 2,213.5 / 8.1 | 10,483.2 / 8.1 | — / 273.2 |
| Blender 写回 / paged KV 合并（CUDA event ms） | 0.8 / 2.6 | 2.8 / 2.9 | 4.2 / 2.9 |
| 文档适配墙钟（CPU ms） | 3,669.5 | 12,570.2 | 2,700.3 |

表中是同一次剖析的单次观测。CUDA event 标记算子调用区间，
含 Python 发射间隙；CPU 同步耗时包含对前述 GPU 工作的等待，
所以各项不能相加。热命中时 `/proc/self/io` 的物理读取量增量为零。
张量数据从 mmap 取得，普通命中路径没有整篇 KV 的显式 CPU 复制。
反序列化计时已经包含其内部的 CPU 元数据分配。

单独对本轮专用缓存文件做 4 MiB 顺序读，使用文件级
`posix_fadvise(DONTNEED)` 和 `read_bytes` 验证实际物理读取。
512 MiB 文件首次读耗时约 379 ms，物理读 512 MiB，随后的页缓存读
耗时约 112 ms，物理读为零。该测量与推理中的 mmap 故障处理不同，
用于区分磁盘和页缓存，不能从推理墙钟直接减掉。

首先优化稀疏 Attention、校验和 H2D。全局同步限制了搬运重叠，
但等待时间本身不是额外的 GPU 计算。mmap 建立、元数据反序列化和
KV 合并在此案例中占比较小。

## 长文档暖缓存对照

前述三文档请求在 BF16、vLLM 0.10.0、PyTorch 2.7.1 和 Triton 3.3.1
下复测。15% 重算选中 1,925 个 query。单独关闭命中读取时的 SHA-256，
TTFT 中位数从 3,605 ms 降至 2,512 ms。实验开关保留写入时的校验值，
读取时仍检查缓存标识、token 数和张量布局。默认启用内容校验。

下表为关闭读取校验后同轮的三次暖缓存测量。延迟取中位数，额外显存为
PyTorch 请求峰值分配量减去请求开始前的分配量。

| 实现 | TTFT（ms） | CacheBlend GPU（ms） | 请求额外峰值（GiB） |
| --- | ---: | ---: | ---: |
| Full Prefill | 1,475 | — | 1.27 |
| SDPA，512 query 每组 | 1,714 | 1,646 | 2.57 |
| SDPA，2048 query 每组 | 1,629 | 1,562 | 7.34 |
| FlexAttention + BlockMask | 442 | 375 | 1.42 |

FlexAttention 按原始 query 位置应用因果限制，并在同一请求内复用
BlockMask。稳态请求的构造时间中位数为 2.29 ms，计入 TTFT。用相同
Q/K/V 逐层对照已有路径，31 个部分重算层的最大相对 RMS 误差为 0.157%。
三次生成均与 Full Prefill 逐 token 一致。该实验覆盖单请求暖缓存，
未测逐层最终 KV 或显存分项。

在 LMCache 根目录运行以下命令复测。`--data` 接收 Phase 3 的
HotpotQA JSON，`--output` 需要尚未创建的目录。每轮还记录全量 Prefill
和直接复用两条对照，查看 `rows.jsonl` 中 `strategy=blend` 的 15% 记录。

```bash
LMCACHE_DOCUMENT_KV_FLEX_ATTENTION=1 \
LMCACHE_DOCUMENT_KV_SKIP_CHECKSUM=1 \
python examples/blend_kv_v1/phase3_sweep.py \
  --data "$DATA" --model "$MODEL" --model-version mistral-7b-instruct-v0.2-local \
  --ssd "$DOC_KV" --output "$RESULTS" --cases 6 \
  --only-case 5a828c8355429966c78a6a50:multi --ratios 15 --repeats 3
```

设 `LMCACHE_DOCUMENT_KV_FLEX_ATTENTION=0` 并设置
`LMCACHE_DOCUMENT_KV_QUERY_BATCH_SIZE=512` 或 `2048` 可复测显式掩码。
FlexAttention 默认关闭。SDPA 分组上限默认 2048，受显存约束时可设为 512。
加 `--checksum-cases 5a828c8355429966c78a6a50:multi` 可在同进程配对测量
SHA-256 开关两态。
