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
